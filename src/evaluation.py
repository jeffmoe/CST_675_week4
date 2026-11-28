"""Evaluate any pricing policy on RidePricingEnv and report the README success metrics.

A policy is either
  * a callable (obs, rng) -> action index, like the baselines and PPO, or
  * an object with a `multiplier(env) -> float` method, which sets the price directly
    (used by the historical static policy, whose prices are not in the discrete action set).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Callable

import numpy as np

from pricing_env import LOCATIONS, MULTIPLIERS, TIERS, RidePricingEnv, SimConfig

Policy = Callable[[np.ndarray, np.random.Generator], int]


class HistoricalStaticPolicy:
    """Charge each rider exactly what the dataset recorded (static per-minute pricing plus noise)."""

    def multiplier(self, env: RidePricingEnv) -> float:
        return env.historical_multiplier()


def _new_group() -> dict:
    return {"requests": 0, "priced": 0, "accepted": 0, "rejected": 0, "no_driver": 0,
            "revenue": 0.0, "multiplier_sum": 0.0}


def _summarize_group(g: dict, episodes: int) -> dict:
    return {
        "requests_per_shift": g["requests"] / episodes,
        "revenue_per_shift_usd": g["revenue"] / episodes,
        "acceptance_rate": g["accepted"] / g["priced"] if g["priced"] else float("nan"),
        "service_rate": g["accepted"] / g["requests"] if g["requests"] else float("nan"),
        "unserved_per_shift": (g["rejected"] + g["no_driver"]) / episodes,
        "mean_multiplier": g["multiplier_sum"] / g["priced"] if g["priced"] else float("nan"),
    }


def evaluate(policy, csv_path: str | Path, config: SimConfig, split: str,
             episodes: int = 200, seed: int = 0) -> dict:
    """Run `episodes` shifts (seeds seed..seed+episodes-1) and return mean per-shift metrics.

    Every policy evaluated with the same split/episodes/seed faces identical requests and arrival
    times; only the riders' accept/decline draws depend on the prices offered.
    """
    env = RidePricingEnv(csv_path, replace(config, split=split))
    rng = np.random.default_rng(seed)
    sets_price = hasattr(policy, "multiplier")

    rewards, revenues, accepted, rejected, no_driver, priced = [], [], [], [], [], []
    multipliers = []
    groups = {"location": defaultdict(_new_group), "loyalty": defaultdict(_new_group)}

    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i)
        total, done = 0.0, False
        while not done:
            if sets_price:
                obs, reward, terminated, truncated, info = env.step_multiplier(policy.multiplier(env))
            else:
                obs, reward, terminated, truncated, info = env.step(policy(obs, rng))
            total += reward
            m = info["multiplier"]
            multipliers.append(m)
            for key, value in (("location", info["location"]), ("loyalty", info["loyalty"])):
                g = groups[key][value]
                g["requests"] += 1
                g["priced"] += 1
                g["multiplier_sum"] += m
                if info["accepted"]:
                    g["accepted"] += 1
                    g["revenue"] += m * info["base_fare"]
                else:
                    g["rejected"] += 1
            for loc, tier in info["lost_no_driver_segments"]:
                for key, value in (("location", loc), ("loyalty", tier)):
                    groups[key][value]["requests"] += 1
                    groups[key][value]["no_driver"] += 1
            done = terminated or truncated
        t = info["episode_totals"]
        rewards.append(total * env.reward_scale)
        revenues.append(t["revenue"])
        accepted.append(t["accepted"])
        rejected.append(t["rejected"])
        no_driver.append(t["no_driver"])
        priced.append(t["accepted"] + t["rejected"])

    by_location = {k: _summarize_group(groups["location"][k], episodes) for k in LOCATIONS if k in groups["location"]}
    by_loyalty = {k: _summarize_group(groups["loyalty"][k], episodes) for k in TIERS if k in groups["loyalty"]}
    loc_mult = [v["mean_multiplier"] for v in by_location.values()]
    rewards, revenues = np.asarray(rewards), np.asarray(revenues)
    ci = lambda x: float(1.96 * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0  # noqa: E731
    requests = config.requests_per_shift
    return {
        "episodes": episodes,
        "reward_usd": float(rewards.mean()),
        "reward_usd_ci95": ci(rewards),
        "revenue_usd": float(revenues.mean()),
        "revenue_usd_ci95": ci(revenues),
        "acceptance_rate": float(np.sum(accepted) / np.sum(priced)),
        "service_rate": float(np.mean(accepted) / requests),
        "unserved_per_shift": float(np.mean(rejected) + np.mean(no_driver)),
        "rejected_per_shift": float(np.mean(rejected)),
        "no_driver_per_shift": float(np.mean(no_driver)),
        "mean_multiplier": float(np.mean(multipliers)),
        "cap_share": float(np.mean(np.asarray(multipliers) >= max(MULTIPLIERS) - 1e-9)),
        "fairness_gap": float(max(loc_mult) - min(loc_mult)),
        "mean_multiplier_by_location": {k: v["mean_multiplier"] for k, v in by_location.items()},
        "by_location": by_location,
        "by_loyalty": by_loyalty,
        "episode_reward_usd": rewards.round(2).tolist(),   # for paired comparisons across policies
        "episode_revenue_usd": revenues.round(2).tolist(),
    }
