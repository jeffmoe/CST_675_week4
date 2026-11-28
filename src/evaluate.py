"""Held-out evaluation: PPO vs. historical static, fixed 1.0x and rule-based pricing.

    python src/evaluate.py --model path/to/model.tar.gz --data data/dynamic_pricing.csv --out results/eval

--model accepts the SageMaker model.tar.gz or a folder holding model.zip and env_config.json.
The simulator is rebuilt from env_config.json, so evaluation uses exactly the training settings,
on the held-out test rows (split="test") with seeds --seed .. --seed + --episodes - 1.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import fixed_1x_policy, rule_based_policy  # noqa: E402
from evaluation import HistoricalStaticPolicy, evaluate  # noqa: E402
from pricing_env import SimConfig  # noqa: E402

TEST_SEED = 20_000  # same seed base as train.py's test_* metrics


def load_artifacts(model_path: Path) -> tuple[PPO, dict]:
    if model_path.is_file() and model_path.name.endswith(".tar.gz"):
        folder = Path(tempfile.mkdtemp(prefix="ppo_model_"))
        with tarfile.open(model_path) as tar:
            tar.extractall(folder, filter="data")
    else:
        folder = model_path
    env_config = json.loads((folder / "env_config.json").read_text())
    return PPO.load(folder / "model.zip", device="cpu"), env_config


def paired_diff(a: list[float], b: list[float]) -> tuple[float, float]:
    """Mean and 95% CI half-width of a - b over the same episodes."""
    d = np.asarray(a) - np.asarray(b)
    return float(d.mean()), float(1.96 * d.std(ddof=1) / np.sqrt(len(d)))


def write_tables(results: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "evaluation_heldout.json").write_text(json.dumps(results, indent=2))
    cols = ["revenue_usd", "revenue_usd_ci95", "reward_usd", "acceptance_rate", "service_rate",
            "unserved_per_shift", "rejected_per_shift", "no_driver_per_shift", "mean_multiplier",
            "cap_share", "fairness_gap"]
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", *cols])
        for name, r in results["policies"].items():
            w.writerow([name, *[round(r[c], 4) for c in cols]])
    for group in ("by_location", "by_loyalty"):
        with open(out / f"{group}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["policy", "segment", "revenue_per_shift_usd", "acceptance_rate", "service_rate",
                        "unserved_per_shift", "mean_multiplier", "requests_per_shift"])
            for name, r in results["policies"].items():
                for seg, g in r[group].items():
                    w.writerow([name, seg, round(g["revenue_per_shift_usd"], 2), round(g["acceptance_rate"], 4),
                                round(g["service_rate"], 4), round(g["unserved_per_shift"], 2),
                                round(g["mean_multiplier"], 4), round(g["requests_per_shift"], 2)])


def print_report(results: dict) -> None:
    pol = results["policies"]
    print(f"\nHeld-out evaluation: {results['episodes']} shifts, test rows, seeds {results['seed']}+")
    print(f"{'policy':<18}{'revenue $':>11}{'+/-95%':>8}{'accept':>8}{'service':>9}{'unserved':>10}"
          f"{'avg mult':>10}{'fair gap':>10}")
    for name, r in pol.items():
        print(f"{name:<18}{r['revenue_usd']:>11,.0f}{r['revenue_usd_ci95']:>8,.0f}{r['acceptance_rate']:>8.1%}"
              f"{r['service_rate']:>9.1%}{r['unserved_per_shift']:>10.1f}{r['mean_multiplier']:>10.3f}"
              f"{r['fairness_gap']:>10.3f}")
    print("\nPPO revenue minus baseline (paired over identical shifts):")
    for name, (d, ci) in results["ppo_vs_baselines_revenue_usd"].items():
        print(f"  vs {name:<16} {d:>+9,.0f}  +/- {ci:,.0f}")
    for group, label in (("by_location", "location"), ("by_loyalty", "loyalty tier")):
        print(f"\nBy {label}: revenue $/shift | acceptance | avg multiplier")
        segments = list(next(iter(pol.values()))[group])
        print(f"{'policy':<18}" + "".join(f"{s:>28}" for s in segments))
        for name, r in pol.items():
            cells = [f"{r[group][s]['revenue_per_shift_usd']:>9,.0f} | {r[group][s]['acceptance_rate']:>5.1%} | "
                     f"{r[group][s]['mean_multiplier']:.2f}" for s in segments]
            print(f"{name:<18}" + "".join(f"{c:>28}" for c in cells))


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/dynamic_pricing.csv"))
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--seed", type=int, default=TEST_SEED)
    p.add_argument("--out", type=Path, default=Path("results/eval"))
    args = p.parse_args(argv)

    model, env_config = load_artifacts(args.model)
    cfg = SimConfig(**env_config["sim_config"])
    ppo = lambda obs, rng: int(model.predict(obs, deterministic=True)[0])  # noqa: E731
    policies = {"ppo": ppo, "historical static": HistoricalStaticPolicy(),
                "fixed 1.0x": fixed_1x_policy, "rule-based": rule_based_policy}

    results = {"episodes": args.episodes, "seed": args.seed, "split": "test",
               "sim_config": env_config["sim_config"], "policies": {}}
    for name, policy in policies.items():
        results["policies"][name] = evaluate(policy, args.data, cfg, "test", args.episodes, args.seed)
    results["ppo_vs_baselines_revenue_usd"] = {
        name: paired_diff(results["policies"]["ppo"]["episode_revenue_usd"], r["episode_revenue_usd"])
        for name, r in results["policies"].items() if name != "ppo"
    }
    write_tables(results, args.out)
    print_report(results)
    print(f"\nWrote {args.out}/evaluation_heldout.json, summary.csv, by_location.csv, by_loyalty.csv")
    return results


if __name__ == "__main__":
    main()
