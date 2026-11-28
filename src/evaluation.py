"""Evaluate any pricing policy on RidePricingEnv and report the README success metrics."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Callable

import numpy as np

from pricing_env import LOCATIONS, MULTIPLIERS, RidePricingEnv, SimConfig

Policy = Callable[[np.ndarray, np.random.Generator], int]


def evaluate(policy: Policy, csv_path: str | Path, config: SimConfig, split: str,
             episodes: int = 200, seed: int = 0) -> dict:
    """Run `episodes` shifts (seeds seed..seed+episodes-1) and return mean per-shift metrics.

    Every policy evaluated with the same split/episodes/seed sees identical shifts.
    """
    env = RidePricingEnv(csv_path, replace(config, split=split))
    rng = np.random.default_rng(seed)
    rewards, revenues, service, rejected, no_driver = [], [], [], [], []
    multipliers, by_location = [], {loc: [] for loc in LOCATIONS}

    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i)
        total, done = 0.0, False
        while not done:
            obs, reward, terminated, truncated, info = env.step(policy(obs, rng))
            total += reward
            multipliers.append(info["multiplier"])
            by_location[info["location"]].append(info["multiplier"])
            done = terminated or truncated
        t = info["episode_totals"]
        rewards.append(total * env.reward_scale)
        revenues.append(t["revenue"])
        service.append(t["accepted"] / t["requests"])
        rejected.append(t["rejected"])
        no_driver.append(t["no_driver"])

    loc_means = {loc: float(np.mean(v)) for loc, v in by_location.items() if v}
    rewards = np.asarray(rewards)
    return {
        "episodes": episodes,
        "reward_usd": float(rewards.mean()),
        "reward_usd_ci95": float(1.96 * rewards.std(ddof=1) / np.sqrt(episodes)) if episodes > 1 else 0.0,
        "revenue_usd": float(np.mean(revenues)),
        "service_rate": float(np.mean(service)),
        "rejected_per_shift": float(np.mean(rejected)),
        "no_driver_per_shift": float(np.mean(no_driver)),
        "mean_multiplier": float(np.mean(multipliers)),
        "cap_share": float(np.mean(np.isclose(multipliers, max(MULTIPLIERS)))),
        "fairness_gap": float(max(loc_means.values()) - min(loc_means.values())),
        "mean_multiplier_by_location": loc_means,
    }
