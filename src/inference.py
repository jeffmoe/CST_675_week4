"""SageMaker inference handlers for the PPO surge-pricing policy.

The endpoint container only needs PyTorch: the policy weights are read straight out of the
Stable-Baselines3 `model.zip` (its `policy.pth` state dict) and rebuilt as a small torch MLP, so
neither stable-baselines3 nor gymnasium has to be installed for serving.

Request (application/json): one object, a list of objects, or {"instances": [...]}. Fields:

    Expected_Ride_Duration   minutes (required)
    Vehicle_Type             Economy | Premium (required)
    Customer_Loyalty_Status  Regular | Silver | Gold (required)
    Location_Category        Rural | Suburban | Urban (required)
    Time_of_Booking          Morning | Afternoon | Evening | Night (required)
    drivers_available_share  free drivers / drivers on shift, 0-1    (optional, default 1.0)
    requests_remaining_share requests left in the shift / expected, 0-1 (optional, default 1.0)
    demand_supply_ratio      requests left / rides the drivers can still complete (optional,
                             default = the start-of-shift value from the training config)

Other keys (e.g. the dataset's Number_of_Riders) are ignored. Response: per request, the chosen
multiplier, base fare, final price, and the policy's probability for every multiplier.
"""

from __future__ import annotations

import io
import json
import os
import re
import zipfile

import torch
from torch import nn

VEHICLES = ("Economy", "Premium")
TIERS = ("Regular", "Silver", "Gold")
LOCATIONS = ("Rural", "Suburban", "Urban")
TIMES = ("Morning", "Afternoon", "Evening", "Night")
CATEGORICAL = (("Vehicle_Type", VEHICLES), ("Customer_Loyalty_Status", TIERS),
               ("Location_Category", LOCATIONS), ("Time_of_Booking", TIMES))
ACTIVATIONS = {"tanh": nn.Tanh, "relu": nn.ReLU}
JSON = "application/json"


# --------------------------------------------------------------------------- loading
def _policy_from_state_dict(state: dict, activation: str) -> nn.Sequential:
    """Rebuild SB3's actor (mlp_extractor.policy_net + action_net) as an nn.Sequential."""
    hidden = sorted({int(m.group(1)) for k in state
                     if (m := re.match(r"mlp_extractor\.policy_net\.(\d+)\.weight", k))})
    layers, act = [], ACTIVATIONS[activation]
    for i in hidden:
        w = state[f"mlp_extractor.policy_net.{i}.weight"]
        lin = nn.Linear(w.shape[1], w.shape[0])
        lin.load_state_dict({"weight": w, "bias": state[f"mlp_extractor.policy_net.{i}.bias"]})
        layers += [lin, act()]
    w = state["action_net.weight"]
    head = nn.Linear(w.shape[1], w.shape[0])
    head.load_state_dict({"weight": w, "bias": state["action_net.bias"]})
    return nn.Sequential(*layers, head).eval()


def model_fn(model_dir: str) -> dict:
    with open(os.path.join(model_dir, "env_config.json")) as f:
        cfg = json.load(f)
    with zipfile.ZipFile(os.path.join(model_dir, "model.zip")) as z:
        state = torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu", weights_only=True)
    policy = _policy_from_state_dict(state, cfg.get("policy_activation", "tanh"))

    sim, coef = cfg["sim_config"], cfg["base_price_coef"]
    norm = cfg.get("obs_normalization") or {}
    # Fallbacks for models trained before env_config.json stored these values (data max duration = 180 min).
    max_duration = norm.get("max_duration", 180.0)
    max_base = norm.get("max_base", coef["intercept"] + coef["per_minute"] * max_duration + coef["premium"])
    mean_ride = norm.get("mean_ride_minutes", 99.59 + sim["pickup_minutes"])
    start_ratio = sim["requests_per_shift"] / (sim["starting_drivers"] * sim["shift_minutes"] / mean_ride)

    expected_in = policy[0].in_features
    if expected_in != cfg["obs_dim"]:
        raise ValueError(f"Policy expects {expected_in} inputs but env_config says {cfg['obs_dim']}")
    return {"policy": policy, "multipliers": cfg["multipliers"], "coef": coef,
            "max_duration": max_duration, "max_base": max_base,
            "ratio_cap": norm.get("ratio_cap", 10.0), "start_ratio": start_ratio}


# ---------------------------------------------------------------------- request I/O
def input_fn(request_body, request_content_type: str = JSON) -> dict:
    if not (request_content_type or JSON).startswith(JSON):
        raise ValueError(f"Unsupported content type {request_content_type!r}; send {JSON}")
    if isinstance(request_body, (bytes, bytearray)):
        request_body = request_body.decode("utf-8")
    data = json.loads(request_body)
    if isinstance(data, dict) and "instances" in data:
        return {"batch": True, "items": data["instances"]}
    if isinstance(data, list):
        return {"batch": True, "items": data}
    return {"batch": False, "items": [data]}


def base_fare(request: dict, ctx: dict) -> float:
    c = ctx["coef"]
    return c["intercept"] + c["per_minute"] * float(request["Expected_Ride_Duration"]) \
        + c["premium"] * (request["Vehicle_Type"] == "Premium")


def build_observation(request: dict, ctx: dict) -> list[float]:
    """Same layout and scaling as RidePricingEnv._obs()."""
    for field, allowed in CATEGORICAL:
        if request.get(field) not in allowed:
            raise ValueError(f"{field} must be one of {allowed}, got {request.get(field)!r}")
    duration = float(request["Expected_Ride_Duration"])
    if duration <= 0:
        raise ValueError("Expected_Ride_Duration must be positive")

    clip01 = lambda x: min(max(float(x), 0.0), 1.0)  # noqa: E731
    obs = [clip01(duration / ctx["max_duration"]), clip01(base_fare(request, ctx) / ctx["max_base"])]
    for field, allowed in CATEGORICAL:
        obs += [1.0 if request[field] == v else 0.0 for v in allowed]
    ratio = float(request.get("demand_supply_ratio", ctx["start_ratio"]))
    obs += [clip01(request.get("drivers_available_share", 1.0)),
            clip01(request.get("requests_remaining_share", 1.0)),
            min(max(ratio, 0.0), ctx["ratio_cap"]) / ctx["ratio_cap"]]
    return obs


def predict_fn(input_data: dict, model: dict) -> dict:
    obs = torch.tensor([build_observation(r, model) for r in input_data["items"]], dtype=torch.float32)
    with torch.no_grad():
        probs = torch.softmax(model["policy"](obs), dim=-1)
    results = []
    for request, p in zip(input_data["items"], probs):
        action = int(torch.argmax(p))  # deterministic policy, as in evaluation
        m = float(model["multipliers"][action])
        fare = base_fare(request, model)
        results.append({
            "multiplier": m,
            "base_fare": round(fare, 2),
            "price": round(m * fare, 2),
            "action": action,
            "probabilities": {str(k): round(float(v), 4) for k, v in zip(model["multipliers"], p)},
        })
    return {"batch": input_data["batch"], "results": results}


def output_fn(prediction: dict, accept: str = JSON) -> str:
    if accept and accept not in ("*/*", JSON) and not accept.startswith(JSON):
        raise ValueError(f"Unsupported accept type {accept!r}; use {JSON}")
    body = prediction["results"] if prediction["batch"] else prediction["results"][0]
    return json.dumps(body)
