"""Train a PPO surge-pricing agent on RidePricingEnv (SageMaker script mode or locally).

SageMaker passes hyperparameters as command-line flags and sets SM_CHANNEL_TRAIN /
SM_MODEL_DIR / SM_OUTPUT_DATA_DIR. Run locally with explicit paths, e.g.

    python src/train.py --train data --model-dir out/model --output-data-dir out/data --total-timesteps 5000

Log lines parsed by SageMaker metric_definitions (CloudWatch):
    episode_reward=<mean $ reward per shift over the last --log-every training episodes>
    val_reward=, val_revenue=, val_service_rate=, val_fairness_gap=, val_cap_share=
    test_reward=, test_revenue=, test_service_rate=, test_fairness_gap=, test_cap_share=
Tune on the val_* metrics (unseen shifts built from training rows); test_* uses held-out rows
and is for reporting only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import BASELINES  # noqa: E402
from evaluation import evaluate  # noqa: E402
from pricing_env import MULTIPLIERS, OBS_DIM, RATIO_CAP, RidePricingEnv, SimConfig  # noqa: E402

VAL_SEED, TEST_SEED = 10_000, 20_000  # evaluation shifts never overlap training seeds


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # PPO hyperparameters
    p.add_argument("--total-timesteps", type=int, default=300_000)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--n-steps", type=int, default=1024, help="rollout length per env")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--n-epochs", type=int, default=10)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--net-arch", type=str, default="64,64", help="hidden layer sizes, comma-separated")
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    # Simulator parameters (defaults match SimConfig)
    p.add_argument("--starting-drivers", type=int, default=SimConfig.starting_drivers)
    p.add_argument("--requests-per-shift", type=int, default=SimConfig.requests_per_shift)
    p.add_argument("--lost-ride-penalty", type=float, default=SimConfig.lost_ride_penalty)
    p.add_argument("--p0", type=float, default=SimConfig.p0)
    p.add_argument("--beta-scale", type=float, default=SimConfig.beta_scale)
    p.add_argument("--acceptance-noise-sd", type=float, default=SimConfig.acceptance_noise_sd)
    # Logging / evaluation
    p.add_argument("--log-every", type=int, default=20, help="print episode_reward every N training episodes")
    p.add_argument("--eval-episodes", type=int, default=200)
    # SageMaker paths
    p.add_argument("--train", type=str, default=os.environ.get("SM_CHANNEL_TRAIN", "data"))
    p.add_argument("--model-dir", type=str, default=os.environ.get("SM_MODEL_DIR", "out/model"))
    p.add_argument("--output-data-dir", type=str, default=os.environ.get("SM_OUTPUT_DATA_DIR", "out/data"))
    return p.parse_args(argv)


def find_csv(channel: str) -> Path:
    path = Path(channel)
    if path.is_file():
        return path
    csvs = sorted(path.glob("*.csv"))
    if len(csvs) != 1:
        raise FileNotFoundError(f"Expected exactly one CSV in {path}, found {[c.name for c in csvs]}")
    return csvs[0]


class EpisodeRewardLogger(BaseCallback):
    """Prints the mean $ reward of recent training episodes in a CloudWatch-parsable format."""

    def __init__(self, every: int, reward_scale: float):
        super().__init__()
        self.every, self.scale = every, reward_scale
        self.recent, self.history, self.episodes = [], [], 0
        self.start = time.time()

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "episode" in info:  # added by the Monitor wrapper at episode end
                self.recent.append(info["episode"]["r"] * self.scale)
                self.episodes += 1
                if len(self.recent) >= self.every:
                    mean = float(np.mean(self.recent))
                    print(f"timesteps={self.num_timesteps} episodes={self.episodes} "
                          f"episode_reward={mean:.2f} elapsed_s={time.time() - self.start:.0f}", flush=True)
                    self.history.append({"timesteps": self.num_timesteps, "episodes": self.episodes,
                                         "episode_reward": mean})
                    self.recent = []
        return True


def print_metrics(prefix: str, m: dict) -> None:
    print(f"{prefix}_reward={m['reward_usd']:.2f} {prefix}_revenue={m['revenue_usd']:.2f} "
          f"{prefix}_service_rate={m['service_rate']:.4f} {prefix}_fairness_gap={m['fairness_gap']:.4f} "
          f"{prefix}_cap_share={m['cap_share']:.4f}", flush=True)


def main(argv=None) -> None:
    args = parse_args(argv)
    csv_path = find_csv(args.train)
    model_dir, data_dir = Path(args.model_dir), Path(args.output_data_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, (os.cpu_count() or 1)))
    print(f"data={csv_path} torch={torch.__version__} cpus={os.cpu_count()} args={vars(args)}", flush=True)

    cfg = SimConfig(
        starting_drivers=args.starting_drivers, requests_per_shift=args.requests_per_shift,
        lost_ride_penalty=args.lost_ride_penalty, p0=args.p0, beta_scale=args.beta_scale,
        acceptance_noise_sd=args.acceptance_noise_sd, split="train",
    )
    vec_env = make_vec_env(RidePricingEnv, n_envs=args.n_envs, seed=args.seed,
                           env_kwargs={"csv_path": str(csv_path), "config": cfg})
    reward_scale = vec_env.get_attr("reward_scale")[0]

    model = PPO(
        "MlpPolicy", vec_env, learning_rate=args.learning_rate, n_steps=args.n_steps,
        batch_size=args.batch_size, n_epochs=args.n_epochs, gamma=args.gamma, gae_lambda=args.gae_lambda,
        clip_range=args.clip_range, ent_coef=args.ent_coef, seed=args.seed, device="cpu", verbose=0,
        policy_kwargs={"net_arch": [int(x) for x in args.net_arch.split(",") if x]},
    )
    logger = EpisodeRewardLogger(args.log_every, reward_scale)
    model.learn(total_timesteps=args.total_timesteps, callback=logger)
    model.save(model_dir / "model.zip")

    # Evaluate PPO (deterministic) and the baselines on identical shifts.
    ppo_policy = lambda obs, rng: int(model.predict(obs, deterministic=True)[0])  # noqa: E731
    policies = {"ppo": ppo_policy, **BASELINES}
    summary = {"val": {}, "test": {}}
    for split_name, env_split, seed in [("val", "train", VAL_SEED), ("test", "test", TEST_SEED)]:
        for name, policy in policies.items():
            summary[split_name][name] = evaluate(policy, csv_path, cfg, env_split, args.eval_episodes, seed)
        print_metrics(split_name, summary[split_name]["ppo"])
        for name in BASELINES:
            m = summary[split_name][name]
            print(f"  {split_name} baseline {name}: reward={m['reward_usd']:.2f} "
                  f"service_rate={m['service_rate']:.4f}", flush=True)

    env = RidePricingEnv(csv_path, cfg)
    env_config = {
        "sim_config": asdict(cfg),
        "multipliers": list(MULTIPLIERS),
        "obs_dim": OBS_DIM,
        "base_price_coef": {"intercept": float(env.base_coef[0]), "per_minute": float(env.base_coef[1]),
                            "premium": float(env.base_coef[2])},
        "reward_scale_usd": float(env.reward_scale),
        # Everything inference.py needs to rebuild observations and the policy without gymnasium/SB3.
        "obs_normalization": {"max_duration": env.max_duration, "max_base": env.max_base, "ratio_cap": RATIO_CAP,
                              "mean_ride_minutes": env._mean_ride_minutes},
        "policy_activation": "tanh",  # SB3 PPO MlpPolicy default
        "hyperparameters": {k: v for k, v in vars(args).items() if k not in ("train", "model_dir", "output_data_dir")},
        "versions": {"torch": torch.__version__, "python": sys.version.split()[0]},
    }
    (model_dir / "env_config.json").write_text(json.dumps(env_config, indent=2))
    (model_dir / "evaluation.json").write_text(json.dumps(summary, indent=2))
    (data_dir / "training_curve.json").write_text(json.dumps(logger.history, indent=2))
    print(f"Saved model.zip, env_config.json, evaluation.json to {model_dir}", flush=True)


if __name__ == "__main__":
    main()
