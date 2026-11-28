"""Tests for src/inference.py: the served policy must match the trained SB3 policy exactly."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import inference  # noqa: E402
import train  # noqa: E402
from pricing_env import LOCATIONS, TIERS, TIMES, VEHICLES, RidePricingEnv, SimConfig  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

CSV = ROOT / "data" / "dynamic_pricing.csv"


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("model")
    train.main(["--train", str(CSV.parent), "--model-dir", str(out), "--output-data-dir", str(out / "data"),
                "--total-timesteps", "2048", "--eval-episodes", "2", "--log-every", "1000"])
    return out


@pytest.fixture(scope="module")
def ctx(model_dir):
    return inference.model_fn(str(model_dir))


def request_from_env(env: RidePricingEnv, obs: np.ndarray) -> dict:
    row = env._rows[env._k]
    return {
        "Expected_Ride_Duration": float(env._duration[row]),
        "Vehicle_Type": VEHICLES[int(np.argmax(obs[2:4]))],
        "Customer_Loyalty_Status": TIERS[int(np.argmax(obs[4:7]))],
        "Location_Category": LOCATIONS[int(np.argmax(obs[7:10]))],
        "Time_of_Booking": TIMES[int(np.argmax(obs[10:14]))],
        "drivers_available_share": float(obs[14]),
        "requests_remaining_share": float(obs[15]),
        "demand_supply_ratio": float(obs[16]) * 10.0,
    }


def test_observation_and_action_match_training(model_dir, ctx):
    sb3 = PPO.load(model_dir / "model.zip", device="cpu")
    env = RidePricingEnv(CSV, SimConfig(split="test"))
    obs, _ = env.reset(seed=5)
    checked, done = 0, False
    while not done:
        req = request_from_env(env, obs)
        np.testing.assert_allclose(inference.build_observation(req, ctx), obs, atol=1e-5)
        served = inference.predict_fn({"batch": False, "items": [req]}, ctx)["results"][0]
        expected = int(sb3.predict(obs, deterministic=True)[0])
        assert served["action"] == expected
        assert served["base_fare"] == pytest.approx(env._base[env._rows[env._k]], abs=0.01)
        obs, _, done, _, _ = env.step(expected)
        checked += 1
    assert checked > 50


def test_round_trip_single_and_batch(ctx):
    req = {"Expected_Ride_Duration": 90, "Vehicle_Type": "Premium", "Customer_Loyalty_Status": "Silver",
           "Location_Category": "Urban", "Time_of_Booking": "Night", "Number_of_Riders": 90}
    single = json.loads(inference.output_fn(inference.predict_fn(inference.input_fn(json.dumps(req)), ctx)))
    assert single["price"] == pytest.approx(single["multiplier"] * single["base_fare"], abs=0.02)
    assert sum(single["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)
    batch = json.loads(inference.output_fn(inference.predict_fn(
        inference.input_fn(json.dumps({"instances": [req, req]}).encode(), "application/json"), ctx)))
    assert len(batch) == 2 and batch[0] == single


def test_rejects_bad_requests(ctx):
    with pytest.raises(ValueError):
        inference.predict_fn(inference.input_fn(json.dumps({"Expected_Ride_Duration": 10})), ctx)
    with pytest.raises(ValueError):
        inference.input_fn("a,b", "text/csv")


def test_fallbacks_for_older_env_config(model_dir, tmp_path):
    cfg = json.loads((model_dir / "env_config.json").read_text())
    new_ctx = inference.model_fn(str(model_dir))
    cfg.pop("obs_normalization"), cfg.pop("policy_activation")
    old = tmp_path / "old"
    old.mkdir()
    (old / "env_config.json").write_text(json.dumps(cfg))
    (old / "model.zip").write_bytes((model_dir / "model.zip").read_bytes())
    old_ctx = inference.model_fn(str(old))
    assert old_ctx["max_base"] == pytest.approx(new_ctx["max_base"])
    assert old_ctx["start_ratio"] == pytest.approx(new_ctx["start_ratio"], rel=1e-3)
