"""Shift-level ride-pricing environment for surge-pricing RL.

One episode is one driver shift. Ride requests are sampled from the dataset,
the agent picks a surge multiplier for each request, and the rider accepts
with a logistic probability that depends on the multiplier, loyalty tier and
vehicle type. An accepted ride takes a driver out of the pool until the ride
(plus pickup) is over, so cheap rides now can leave no drivers for later
requests. Requests that arrive while every driver is busy are lost without a
pricing decision.

Calibration (see notebooks/01_eda.ipynb, section 6):
    P(accept | m) = sigmoid(logit(p0) - beta_ref * k_tier * k_vehicle * (m - 1))
with beta_ref = 1 / (1 - p0), which makes the historical price (m = 1.0)
revenue-optimal for Regular Economy riders when drivers are unlimited.

Observation (all values in [0, 1], float32):
    0      duration / max duration in the data
    1      base fare / max base fare in the data
    2-3    vehicle one-hot      (Economy, Premium)
    4-6    loyalty one-hot      (Regular, Silver, Gold)
    7-9    location one-hot     (Rural, Suburban, Urban)
    10-13  time-of-day one-hot  (Morning, Afternoon, Evening, Night)
    14     drivers remaining    free drivers / starting drivers
    15     steps remaining      requests left in the shift (incl. this one) / requests per shift
    16     rider-to-driver ratio  min(ratio, RATIO_CAP) / RATIO_CAP, where
           ratio = requests left / rides the drivers can still complete this shift
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

MULTIPLIERS = (0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0)

VEHICLES = ("Economy", "Premium")
TIERS = ("Regular", "Silver", "Gold")
LOCATIONS = ("Rural", "Suburban", "Urban")
TIMES = ("Morning", "Afternoon", "Evening", "Night")

RATIO_CAP = 10.0
OBS_DIM = 2 + len(VEHICLES) + len(TIERS) + len(LOCATIONS) + len(TIMES) + 3
REQUIRED_COLUMNS = (
    "Location_Category", "Customer_Loyalty_Status", "Time_of_Booking",
    "Vehicle_Type", "Expected_Ride_Duration", "Historical_Cost_of_Ride",
)


@dataclass
class SimConfig:
    """Every assumed simulator parameter in one place."""

    shift_minutes: float = 480.0
    requests_per_shift: int = 150
    starting_drivers: int = 20
    pickup_minutes: float = 5.0
    p0: float = 0.80                      # acceptance at 1.0x
    beta_scale: float = 1.0               # multiplies beta_ref (sensitivity analysis)
    tier_factor: dict = field(default_factory=lambda: {"Regular": 1.0, "Silver": 0.85, "Gold": 0.70})
    vehicle_factor: dict = field(default_factory=lambda: {"Economy": 1.0, "Premium": 0.75})
    lost_ride_penalty: float = 0.3        # lambda: penalty = lambda * base fare per lost ride; 0 disables
    acceptance_noise_sd: float = 0.0      # per-episode shift of logit(p0) (domain randomization)
    time_of_day: str | None = None        # fix the shift's time bucket; None = random each episode
    split: str = "train"                  # "train", "test" or "all"
    test_fraction: float = 0.2
    split_seed: int = 42

    @property
    def beta_ref(self) -> float:
        return self.beta_scale / (1.0 - self.p0)


def _split_rows(df: pd.DataFrame, cfg: SimConfig) -> pd.Series:
    """Boolean mask of test rows, stratified by vehicle x location and fixed by split_seed."""
    rng = np.random.default_rng(cfg.split_seed)
    is_test = pd.Series(False, index=df.index)
    for _, idx in df.groupby(["Vehicle_Type", "Location_Category"]).groups.items():
        idx = np.asarray(idx)
        n_test = int(round(len(idx) * cfg.test_fraction))
        is_test[rng.choice(idx, size=n_test, replace=False)] = True
    return is_test


def fit_base_price(train: pd.DataFrame) -> np.ndarray:
    """OLS of historical cost on duration and a Premium dummy: returns [intercept, per_minute, premium]."""
    X = np.column_stack([
        np.ones(len(train)),
        train["Expected_Ride_Duration"].to_numpy(float),
        (train["Vehicle_Type"] == "Premium").to_numpy(float),
    ])
    coef, *_ = np.linalg.lstsq(X, train["Historical_Cost_of_Ride"].to_numpy(float), rcond=None)
    return coef


class RidePricingEnv(gym.Env):
    """Price each ride request in a shift with a limited, depleting driver pool."""

    metadata = {"render_modes": []}

    def __init__(self, csv_path: str | Path, config: SimConfig | None = None):
        super().__init__()
        self.cfg = config or SimConfig()
        if self.cfg.split not in ("train", "test", "all"):
            raise ValueError("split must be 'train', 'test' or 'all'")

        df = pd.read_csv(csv_path)
        missing = set(REQUIRED_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"CSV is missing columns: {sorted(missing)}")

        # Base price is always fitted on training rows so test rows never shape it.
        is_test = _split_rows(df, self.cfg)
        self.base_coef = fit_base_price(df[~is_test])
        rows = {"train": df[~is_test], "test": df[is_test], "all": df}[self.cfg.split].reset_index(drop=True)

        duration = rows["Expected_Ride_Duration"].to_numpy(float)
        premium = (rows["Vehicle_Type"] == "Premium").to_numpy(float)
        base = self.base_coef[0] + self.base_coef[1] * duration + self.base_coef[2] * premium
        all_base = self.base_coef[0] + self.base_coef[1] * df["Expected_Ride_Duration"].to_numpy(float) \
            + self.base_coef[2] * (df["Vehicle_Type"] == "Premium").to_numpy(float)
        max_duration = float(df["Expected_Ride_Duration"].max())
        max_base = float(all_base.max())
        self.max_duration, self.max_base = max_duration, max_base  # observation scaling, saved for serving

        # Precompute per-row arrays used every step.
        self._duration = duration
        self._base = base
        self._historical = rows["Historical_Cost_of_Ride"].to_numpy(float)
        self._time = rows["Time_of_Booking"].to_numpy()
        self._beta = self.cfg.beta_ref * (
            rows["Customer_Loyalty_Status"].map(self.cfg.tier_factor).to_numpy(float)
            * rows["Vehicle_Type"].map(self.cfg.vehicle_factor).to_numpy(float)
        )
        self._location = rows["Location_Category"].to_numpy()
        self._loyalty = rows["Customer_Loyalty_Status"].to_numpy()
        self._vehicle = rows["Vehicle_Type"].to_numpy()
        onehots = [pd.get_dummies(pd.Categorical(rows[c], categories=cats)).to_numpy(np.float32)
                   for c, cats in [("Vehicle_Type", VEHICLES), ("Customer_Loyalty_Status", TIERS),
                                   ("Location_Category", LOCATIONS), ("Time_of_Booking", TIMES)]]
        self._request_feats = np.column_stack([
            np.clip(duration / max_duration, 0, 1), np.clip(base / max_base, 0, 1), *onehots,
        ]).astype(np.float32)
        self._rows_by_time = {t: np.flatnonzero(self._time == t) for t in TIMES}
        self._mean_ride_minutes = float(df["Expected_Ride_Duration"].mean()) + self.cfg.pickup_minutes

        self.reward_scale = float(base.mean())  # rewards are in units of an average fare
        self.multipliers = np.array(MULTIPLIERS, dtype=np.float64)
        self.action_space = spaces.Discrete(len(MULTIPLIERS))
        self.observation_space = spaces.Box(0.0, 1.0, shape=(OBS_DIM,), dtype=np.float32)

    # ------------------------------------------------------------------ helpers
    def _free_drivers(self) -> int:
        return int(np.sum(self._return_at <= self._now))

    def _ratio(self) -> float:
        """Requests left / rides the driver pool can still complete before the shift ends."""
        time_left = np.maximum(self.cfg.shift_minutes - np.maximum(self._return_at, self._now), 0.0)
        capacity = time_left.sum() / self._mean_ride_minutes
        requests_left = self.cfg.requests_per_shift - self._k
        return requests_left / max(capacity, 1e-6)

    def _obs(self) -> np.ndarray:
        n = self.cfg.requests_per_shift
        dynamic = np.array([
            self._free_drivers() / self.cfg.starting_drivers,
            (n - self._k) / n,
            min(self._ratio(), RATIO_CAP) / RATIO_CAP,
        ], dtype=np.float32)
        return np.concatenate([self._request_feats[self._rows[self._k]], dynamic])

    def _advance_to_servable(self) -> list[int]:
        """Skip requests that arrive with no free driver; return the dataset rows that were lost."""
        lost_rows = []
        while self._k < self.cfg.requests_per_shift:
            self._now = self._arrivals[self._k]
            if self._free_drivers() > 0:
                break
            lost_rows.append(int(self._rows[self._k]))
            self._k += 1
        return lost_rows

    def historical_multiplier(self) -> float:
        """Multiplier that reproduces the current request's recorded historical price.

        Used only to evaluate the historical static policy: the recorded price divided by the
        fitted base fare, so it carries the data's per-ride noise and is not limited to MULTIPLIERS.
        """
        row = self._rows[self._k]
        return float(self._historical[row] / self._base[row])

    # --------------------------------------------------------------------- API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        rng = self.np_random
        n = self.cfg.requests_per_shift

        self._shift_time = self.cfg.time_of_day or str(rng.choice(TIMES))
        pool = self._rows_by_time[self._shift_time]
        if len(pool) == 0:
            raise ValueError(f"No rows for time of day {self._shift_time!r} in split {self.cfg.split!r}")
        self._rows = rng.choice(pool, size=n, replace=True)
        self._arrivals = np.sort(rng.uniform(0.0, self.cfg.shift_minutes, size=n))
        self._return_at = np.zeros(self.cfg.starting_drivers)  # minute each driver is next free
        self._logit_p0 = np.log(self.cfg.p0 / (1 - self.cfg.p0)) + rng.normal(0.0, self.cfg.acceptance_noise_sd) \
            if self.cfg.acceptance_noise_sd > 0 else np.log(self.cfg.p0 / (1 - self.cfg.p0))
        self._k, self._now = 0, 0.0
        self._totals = {"revenue": 0.0, "accepted": 0, "rejected": 0, "no_driver": 0}

        self._advance_to_servable()  # first request always has a free driver; kept for symmetry
        return self._obs(), {"time_of_day": self._shift_time}

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action!r}")
        return self.step_multiplier(float(self.multipliers[int(action)]))

    def step_multiplier(self, m: float):
        """Step with an explicit multiplier (any positive value). step() maps actions onto this."""
        if self._k >= self.cfg.requests_per_shift:
            raise RuntimeError("Episode is over; call reset()")
        if not m > 0:
            raise ValueError(f"Multiplier must be positive, got {m!r}")

        row = self._rows[self._k]
        base = float(self._base[row])
        p_accept = 1.0 / (1.0 + np.exp(-(self._logit_p0 - self._beta[row] * (m - 1.0))))
        accepted = bool(self.np_random.random() < p_accept)

        reward = 0.0
        if accepted:
            fare = m * base
            reward += fare
            self._totals["revenue"] += fare
            self._totals["accepted"] += 1
            driver = int(np.argmin(self._return_at))  # any free driver; earliest-free is free
            self._return_at[driver] = self._now + self.cfg.pickup_minutes + self._duration[row]
        else:
            reward -= self.cfg.lost_ride_penalty * base
            self._totals["rejected"] += 1

        info = {
            "multiplier": m, "base_fare": base, "accepted": accepted, "p_accept": p_accept,
            "location": self._location[row], "loyalty": self._loyalty[row], "vehicle": self._vehicle[row],
        }

        self._k += 1
        lost_rows = self._advance_to_servable()
        reward -= self.cfg.lost_ride_penalty * float(self._base[np.asarray(lost_rows, dtype=int)].sum())
        self._totals["no_driver"] += len(lost_rows)
        info["lost_no_driver"] = len(lost_rows)
        info["lost_no_driver_segments"] = [(self._location[r], self._loyalty[r]) for r in lost_rows]

        terminated = self._k >= self.cfg.requests_per_shift
        if terminated:
            obs = np.zeros(OBS_DIM, dtype=np.float32)
            info["episode_totals"] = dict(self._totals, requests=self.cfg.requests_per_shift)
        else:
            obs = self._obs()
        return obs, reward / self.reward_scale, terminated, False, info
