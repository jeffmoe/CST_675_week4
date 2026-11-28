"""Tests for the evaluation helpers (pytest tests -q)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baselines import fixed_1x_policy, rule_based_policy  # noqa: E402
from evaluation import HistoricalStaticPolicy, evaluate  # noqa: E402
from pricing_env import RidePricingEnv, SimConfig  # noqa: E402

CSV = ROOT / "data" / "dynamic_pricing.csv"


@pytest.fixture(scope="module")
def results():
    cfg = SimConfig()
    return {name: evaluate(p, CSV, cfg, "test", episodes=20, seed=123)
            for name, p in [("historical", HistoricalStaticPolicy()), ("fixed", fixed_1x_policy),
                            ("rule", rule_based_policy)]}


def test_segment_counts_add_up(results):
    for r in results.values():
        for group in ("by_location", "by_loyalty"):
            total = sum(g["requests_per_shift"] for g in r[group].values())
            assert total == pytest.approx(150)
            unserved = sum(g["unserved_per_shift"] for g in r[group].values())
            assert unserved == pytest.approx(r["unserved_per_shift"])


def test_fixed_policy_has_no_location_gap(results):
    assert results["fixed"]["fairness_gap"] == pytest.approx(0.0)
    assert results["fixed"]["mean_multiplier"] == pytest.approx(1.0)


def test_historical_policy_reproduces_recorded_prices():
    env = RidePricingEnv(CSV, SimConfig(split="test"))
    env.reset(seed=0)
    row = env._rows[env._k]
    m = env.historical_multiplier()
    _, _, _, _, info = env.step_multiplier(m)
    assert m * info["base_fare"] == pytest.approx(env._historical[row])


def test_historical_multipliers_center_on_one(results):
    # The base fare is a regression of the recorded prices, so recorded/base averages close to 1.
    assert results["historical"]["mean_multiplier"] == pytest.approx(1.0, abs=0.05)


def test_step_multiplier_rejects_nonpositive():
    env = RidePricingEnv(CSV, SimConfig())
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step_multiplier(0.0)
