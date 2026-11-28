"""Non-learning pricing policies used as baselines for the PPO agent.

Each policy maps (observation, rng) -> action index for RidePricingEnv.
"""

from __future__ import annotations

import numpy as np

from pricing_env import MULTIPLIERS, RATIO_CAP

RATIO_INDEX = -1  # last observation entry: scaled rider-to-driver ratio
FIXED_1X = MULTIPLIERS.index(1.0)

# Upper bound of live rider-to-driver ratio -> multiplier. Near capacity keeps the
# historical price; the multiplier rises as demand outruns supply. Thresholds were
# picked from four candidates on the TRAIN split (150 shifts, seeds 1000+) at 10, 20
# and 60 drivers, so test-split comparisons stay out-of-sample.
RULE_STEPS = ((1.5, 1.0), (2.0, 1.15), (3.0, 1.3), (float("inf"), 1.5))


def random_policy(obs: np.ndarray, rng: np.random.Generator) -> int:
    return int(rng.integers(len(MULTIPLIERS)))


def fixed_1x_policy(obs: np.ndarray, rng: np.random.Generator) -> int:
    return FIXED_1X


def rule_based_policy(obs: np.ndarray, rng: np.random.Generator) -> int:
    ratio = float(obs[RATIO_INDEX]) * RATIO_CAP
    for upper, multiplier in RULE_STEPS:
        if ratio < upper:
            return MULTIPLIERS.index(multiplier)
    raise AssertionError("unreachable")


BASELINES = {"random": random_policy, "fixed 1.0x": fixed_1x_policy, "rule-based": rule_based_policy}
