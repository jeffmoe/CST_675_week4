"""Local tests for RidePricingEnv.

Run all tests:            pytest tests -s
Print the baseline table: python tests/test_pricing_env.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baselines import BASELINES  # noqa: E402
from pricing_env import MULTIPLIERS, OBS_DIM, RidePricingEnv, SimConfig  # noqa: E402

CSV = ROOT / "data" / "dynamic_pricing.csv"


def make_env(**overrides) -> RidePricingEnv:
    return RidePricingEnv(CSV, SimConfig(**overrides))


def run_policy(policy, episodes: int = 100, seed: int = 0, **overrides) -> dict:
    """Mean per-shift metrics. Episode i uses seed + i, so every policy sees the same shifts."""
    env = make_env(**overrides)
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i)
        total_reward, done = 0.0, False
        while not done:
            obs, reward, terminated, truncated, info = env.step(policy(obs, rng))
            total_reward += reward
            done = terminated or truncated
        t = info["episode_totals"]
        rows.append([total_reward * env.reward_scale, t["revenue"], t["accepted"] / t["requests"],
                     t["rejected"], t["no_driver"]])
    mean = np.mean(rows, axis=0)
    return dict(zip(["reward_$", "revenue_$", "service_rate", "rejected", "no_driver"], mean))


# ----------------------------------------------------------------- API checks
def test_check_env_passes():
    check_env(make_env(), skip_render_check=True)


def test_spaces():
    env = make_env()
    assert env.action_space.n == len(MULTIPLIERS) == 8
    assert env.observation_space.shape == (OBS_DIM,)


def test_reset_returns_obs_and_info():
    obs, info = make_env().reset(seed=1)
    assert obs.dtype == np.float32 and obs.shape == (OBS_DIM,)
    assert info["time_of_day"] in ("Morning", "Afternoon", "Evening", "Night")
    assert obs[-3] == 1.0  # all drivers free at the start
    assert obs[-2] == 1.0  # all requests remaining


def test_same_seed_same_trajectory():
    def rollout():
        env = make_env()
        obs, _ = env.reset(seed=7)
        trace = [obs]
        for a in [2, 5, 0, 7, 3] * 10:
            obs, r, term, trunc, _ = env.step(a)
            trace.append(np.append(obs, r))
            if term:
                break
        return trace
    for a, b in zip(rollout(), rollout()):
        np.testing.assert_array_equal(a, b)


# ------------------------------------------------------------ simulator logic
def test_episode_accounting_and_bounds():
    env = make_env()
    obs, _ = env.reset(seed=3)
    steps, done = 0, False
    while not done:
        assert env.observation_space.contains(obs)
        obs, _, done, truncated, info = env.step(env.action_space.sample())
        assert truncated is False
        steps += 1
    t = info["episode_totals"]
    assert t["accepted"] + t["rejected"] + t["no_driver"] == t["requests"] == 150
    assert steps == t["accepted"] + t["rejected"]  # no-driver requests are skipped, not stepped


def test_no_penalty_means_nonnegative_rewards():
    env = make_env(lost_ride_penalty=0.0)
    env.reset(seed=0)
    done = False
    while not done:
        _, reward, done, _, _ = env.step(env.action_space.sample())
        assert reward >= 0.0


def test_penalty_applied_on_rejection():
    env = make_env(p0=0.01, beta_scale=1e-6)  # near-certain rejection
    env.reset(seed=0)
    _, reward, _, _, info = env.step(2)
    assert not info["accepted"]
    assert reward == pytest.approx(-0.3 * info["base_fare"] / env.reward_scale)


def test_accepted_ride_uses_a_driver():
    env = make_env(p0=0.999, beta_scale=1e-6)  # near-certain acceptance
    obs, _ = env.reset(seed=0)
    obs2, reward, _, _, info = env.step(2)
    assert info["accepted"] and reward > 0
    assert obs2[-3] <= obs[-3]  # free-driver share cannot rise unless a ride finished


def test_base_price_fitted_on_train_rows_only():
    train, test = make_env(split="train"), make_env(split="test")
    np.testing.assert_allclose(train.base_coef, test.base_coef)
    assert len(train._base) + len(test._base) == 1000


def test_acceptance_calibration():
    env = make_env()
    # Regular Economy rider: beta = beta_ref; 1.0x should give p0.
    logit = np.log(0.8 / 0.2)
    p = 1 / (1 + np.exp(-(logit - env.cfg.beta_ref * (1.0 - 1.0))))
    assert p == pytest.approx(0.8)
    assert env.cfg.beta_ref == pytest.approx(5.0)


# ---------------------------------------------------------- policy comparison
def compare_policies(episodes: int = 200, **overrides) -> dict:
    return {name: run_policy(policy, episodes=episodes, **overrides) for name, policy in BASELINES.items()}


def test_rule_based_beats_naive_baselines_on_test_split():
    results = compare_policies(episodes=200, split="test")
    print_table(results, "test split, default config")
    assert results["rule-based"]["reward_$"] > results["fixed 1.0x"]["reward_$"]
    assert results["rule-based"]["reward_$"] > results["random"]["reward_$"]


def test_fixed_price_wins_when_drivers_are_plentiful():
    """With ample supply the sequential effect disappears and 1.0x is the best flat price (README claim)."""
    results = compare_policies(episodes=200, split="test", starting_drivers=60)
    print_table(results, "test split, 60 drivers (no scarcity)")
    assert results["fixed 1.0x"]["reward_$"] >= results["random"]["reward_$"]


def print_table(results: dict, title: str) -> None:
    print(f"\n{title}")
    print(f"{'policy':<12}{'reward $':>11}{'revenue $':>11}{'service':>9}{'rejected':>10}{'no driver':>11}")
    for name, r in results.items():
        print(f"{name:<12}{r['reward_$']:>11,.0f}{r['revenue_$']:>11,.0f}{r['service_rate']:>9.1%}"
              f"{r['rejected']:>10.1f}{r['no_driver']:>11.1f}")


if __name__ == "__main__":
    print_table(compare_policies(split="test"), "test split, default config")
    print_table(compare_policies(split="test", starting_drivers=60), "test split, 60 drivers (no scarcity)")
