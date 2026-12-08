"""Train and evaluate DQN and Double DQN in an hourly BTC cash/long environment."""

import argparse
import hashlib
import json
import math
import platform
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import t as student_t
from torch import nn

METHODS = {
    "DQN": ("dqn", 0.0),
    "DDQN": ("ddqn", 0.0),
    "DDQN risk 5": ("ddqn", 5.0),
    "DDQN risk 20": ("ddqn", 20.0),
}
BASELINES = ("Cash", "Buy & Hold", "Momentum")
METRICS = ("return", "sharpe", "mdd", "volatility", "turnover", "exposure")
LAGS = 24
WARMUP = LAGS + 1
FEATURES = LAGS + 3
STATE_SIZE = FEATURES + 1
HOURS_PER_YEAR = 365 * 24
EPISODE_STEPS = 512
REPLAY_CAPACITY = 50_000
BATCH_SIZE = 64
LEARNING_STARTS = 256
UPDATE_EVERY = 4
TARGET_SYNC_EVERY = 500
DISCOUNT = 0.99


def synthetic(n=6000):
    """Artificial hourly series for software checks only."""
    rng = np.random.default_rng(2026)
    phase = (np.arange(n) // 600) % 3
    returns = np.array([0.0006, -0.0006, 0.0])[phase]
    returns += np.array([0.004, 0.008, 0.003])[phase] * rng.normal(size=n)
    opens = 40_000 * np.exp(np.cumsum(returns))
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2020-01-01", periods=n, freq="h", tz="UTC"),
            "open": opens,
            "close": opens * np.exp(rng.normal(0, 0.001, n)),
            "volume": rng.lognormal(4, 0.5, n),
        }
    )


def load_data(path, *, allow_gaps=False):
    """Read a UTC hour-aligned market CSV, rejecting gaps by default."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()
    if df.columns.duplicated().any():
        raise ValueError("CSV contains duplicate column names after normalization.")
    if "timestamp" not in df:
        aliases = ("date", "datetime", "datetime_utc", "open_time", "time")
        alias = next((name for name in aliases if name in df), None)
        if alias is not None:
            df = df.rename(columns={alias: "timestamp"})
    required = {"timestamp", "open", "close", "volume"}
    if missing := required - set(df.columns):
        raise ValueError(f"CSV missing columns: {', '.join(sorted(missing))}")
    if df.empty or df.timestamp.isna().any():
        raise ValueError("CSV is empty or contains missing timestamps.")

    if pd.api.types.is_numeric_dtype(df.timestamp):
        # Binance spot switched from milliseconds to microseconds in January 2025.
        values = df.timestamp.to_numpy()
        if not np.isfinite(values).all() or np.any(values != np.trunc(values)):
            raise ValueError("Unix timestamps must be finite integers.")
        timestamps = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
        magnitudes = np.abs(values)
        units = {
            "s": magnitudes < 10**12,
            "ms": (magnitudes >= 10**12) & (magnitudes < 10**15),
            "us": magnitudes >= 10**15,
        }
        for unit, mask in units.items():
            timestamps.loc[mask] = pd.to_datetime(
                df.timestamp.loc[mask].astype("int64"), unit=unit, utc=True
            )
        df["timestamp"] = timestamps
    else:
        df["timestamp"] = pd.to_datetime(df.timestamp, format="mixed", utc=True)

    numeric = ["open", "close", "volume"]
    df[numeric] = df[numeric].apply(pd.to_numeric, errors="raise")
    if (
        not np.isfinite(df[numeric].to_numpy()).all()
        or (df[["open", "close"]] <= 0).any().any()
        or (df.volume < 0).any()
    ):
        raise ValueError("Expected finite positive prices and nonnegative volume.")
    df = df.sort_values("timestamp").reset_index(drop=True)
    if df.timestamp.isna().any() or not df.timestamp.eq(df.timestamp.dt.floor("h")).all():
        raise ValueError("Timestamps must align to UTC hours.")
    if df.timestamp.duplicated().any():
        raise ValueError("Duplicate UTC hours.")
    if not allow_gaps and not df.timestamp.diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Missing hours. Supply contiguous hourly bars or allow training gaps.")
    return df


def prepare(df):
    """Build causal features and fit the scaler on training decisions only."""
    n = len(df)
    if n < 1000:
        raise ValueError("Need at least 1000 contiguous hourly bars.")

    returns = np.log(df.close).diff()
    rolling = returns.rolling(LAGS)
    raw = pd.DataFrame({f"lag{k}": returns.shift(k) for k in range(1, LAGS + 1)})
    raw["volatility"] = rolling.std().shift(1)
    raw["momentum"] = rolling.sum().shift(1)
    raw["volume"] = np.log1p(df.volume).shift(1)

    timestamps = df.timestamp
    if (
        timestamps.iloc[0] <= pd.Timestamp("2020-01-01T00:00:00Z")
        and timestamps.iloc[-1] >= pd.Timestamp("2025-12-31T23:00:00Z")
    ):
        c1 = int(timestamps.searchsorted(pd.Timestamp("2024-01-01T00:00:00Z")))
        c2 = int(timestamps.searchsorted(pd.Timestamp("2025-01-01T00:00:00Z")))
    else:
        c1, c2 = int(n * 0.70), int(n * 0.85)
    # The last open in each partition is a mark, never the start of a trade.
    split = {"train": (WARMUP, c1 - 1), "val": (c1, c2 - 1), "test": (c2, n - 1)}
    # A state uses 25 completed candles for its 24 close-to-close returns.
    # Invalidate the entire state after a gap until all 25 candles are present.
    contiguous = timestamps.diff(WARMUP).eq(pd.Timedelta(hours=WARMUP)).to_numpy()
    raw.loc[~contiguous, :] = np.nan
    values = raw.to_numpy()
    for name in ("val", "test"):
        left, right = split[name]
        if not contiguous[left:right + 1].all():
            raise ValueError(f"Missing market data in {name} or its feature lookback.")
    start, end = split["train"]
    training_decisions = contiguous[start:end] & contiguous[start + 1:end + 1]
    training_values = values[start:end][training_decisions]
    if len(training_values) < LEARNING_STARTS:
        raise ValueError("Too few eligible training decisions after gap exclusion.")
    mean = training_values.mean(axis=0)
    std = training_values.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    features = np.clip((values - mean) / std, -10, 10).astype(np.float32)
    return features, raw.momentum.to_numpy(), split, mean, std


def decision_runs(features, bounds):
    """Return inclusive open bounds for contiguous runs with usable states."""
    start, end = bounds
    available = np.isfinite(features[start:end + 1]).all(axis=1)
    change = np.diff(np.r_[False, available, False].astype(np.int8))
    left = np.flatnonzero(change == 1) + start
    right = np.flatnonzero(change == -1) + start - 1
    return [(int(l), int(r)) for l, r in zip(left, right) if l < r]


class TradingEnv:
    """Execute a fully cash or long target position at the candle open."""

    def __init__(self, x, prices, fee=0.001, risk=0.0):
        self.x = x
        self.prices = prices
        self.fee = fee
        self.risk = risk

    def reset(self, start, end):
        if not 0 <= start < end < len(self.prices):
            raise ValueError("Invalid episode bounds.")
        self.i = start
        self.end = end
        self.pos = 0
        self.equity = 1.0
        return self.obs()

    def obs(self):
        observation = np.empty(self.x.shape[1] + 1, dtype=np.float32)
        observation[:-1] = self.x[self.i]
        observation[-1] = self.pos
        return observation

    def step(self, action):
        if action not in (0, 1) or self.i >= self.end:
            raise ValueError("Invalid action or episode already ended.")
        turnover = abs(action - self.pos)
        market = self.prices[self.i + 1] / self.prices[self.i] - 1.0
        gross = (1.0 - self.fee * turnover) * (1.0 + action * market)
        net = gross - 1.0
        self.equity *= gross
        reward = 100.0 * (math.log(gross) - self.risk * min(0.0, net) ** 2)
        self.i += 1
        self.pos = action
        return (
            self.obs(),
            reward,
            self.i == self.end,
            {"net": net, "equity": self.equity, "turnover": turnover, "position": action},
        )


class QNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_SIZE, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.net(x)


class Replay:
    def __init__(self, capacity=REPLAY_CAPACITY):
        self.states = np.empty((capacity, STATE_SIZE), dtype=np.float32)
        self.next_states = np.empty_like(self.states)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.terminals = np.empty(capacity, dtype=np.float32)
        self.capacity = capacity
        self.count = 0

    def add(self, state, action, reward, next_state, terminal):
        i = self.count % self.capacity
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.terminals[i] = terminal
        self.count += 1

    def sample(self, rng, device):
        indices = rng.integers(0, min(self.count, self.capacity), BATCH_SIZE)
        arrays = self.states, self.actions, self.rewards, self.next_states, self.terminals
        return tuple(torch.as_tensor(array[indices], device=device) for array in arrays)


def evaluate(net, env, bounds, momentum, device, baseline=None):
    """Run a greedy policy or baseline through exactly the same transitions."""
    start, end = bounds
    env.reset(start, end)
    if baseline is None:
        # Price features are exogenous. Score both possible inventory states in
        # batches, then follow the one realized path without any future inputs.
        states = np.empty((end - start, 2, STATE_SIZE), dtype=np.float32)
        states[:, :, :-1] = env.x[start:end, None, :]
        states[:, :, -1] = [0.0, 1.0]
        with torch.no_grad():
            inputs = torch.as_tensor(states.reshape(-1, STATE_SIZE), device=device)
            policy = net(inputs).argmax(dim=1).cpu().numpy().reshape(-1, 2)
    elif baseline == "Cash":
        policy = np.zeros((end - start, 2), dtype=np.int64)
    elif baseline == "Buy & Hold":
        policy = np.ones((end - start, 2), dtype=np.int64)
    elif baseline == "Momentum":
        signals = (momentum[start:end] > 0).astype(np.int64)
        policy = np.repeat(signals[:, None], 2, axis=1)
    else:
        raise ValueError(f"Unknown baseline {baseline!r}.")

    rows = []
    for i in range(end - start):
        action = int(policy[i, env.pos])
        _, reward, _, info = env.step(action)
        rows.append((env.i, reward, info["net"], info["equity"], info["turnover"], action))
    return pd.DataFrame(
        rows, columns=["index", "reward", "net", "equity", "turnover", "position"]
    )


def metrics(rows):
    returns = rows.net.to_numpy()
    equity = np.r_[1.0, rows.equity.to_numpy()]
    hourly_std = returns.std(ddof=1)
    annual_volatility = float(hourly_std * math.sqrt(HOURS_PER_YEAR))
    return {
        "return": float(equity[-1] - 1.0),
        "sharpe": (
            float(returns.mean() / hourly_std * math.sqrt(HOURS_PER_YEAR))
            if hourly_std > 1e-12
            else np.nan
        ),
        "mdd": float(np.max(1.0 - equity / np.maximum.accumulate(equity))),
        "volatility": annual_volatility,
        "turnover": float(rows.turnover.mean()),
        "exposure": float(rows.position.mean()),
    }


@torch.no_grad()
def bootstrap_values(online, target, next_states, method):
    target_values = target(next_states)
    if method == "ddqn":
        best_actions = online(next_states).argmax(dim=1, keepdim=True)
        return target_values.gather(1, best_actions).squeeze(1)
    return target_values.max(dim=1).values


def train(method, risk, seed, env, bounds, val, momentum, steps, device, path, lr):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    online = QNet().to(device)
    target = QNet().to(device)
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.Adam(online.parameters(), lr=lr)
    replay = Replay()
    runs = decision_runs(env.x, bounds)
    horizons = [min(EPISODE_STEPS, right - left) for left, right in runs]
    start_counts = np.cumsum(
        [right - left - horizon + 1 for (left, right), horizon in zip(runs, horizons)]
    )
    validation_env = TradingEnv(env.x, env.prices, env.fee, risk)
    validation_interval = max(1000, steps // 5)
    log = []
    best_score = -math.inf
    best_step = 0
    best_state = {}
    done = True
    reward_total = 0.0
    reward_count = 0

    for step in range(1, steps + 1):
        if done:
            # Sample uniformly among available episode starts, none crossing gaps.
            offset = int(rng.integers(start_counts[-1]))
            run = int(start_counts.searchsorted(offset, side="right"))
            if run:
                offset -= start_counts[run - 1]
            run_start, run_end = runs[run]
            left = int(run_start + offset)
            state = env.reset(left, left + horizons[run])
        epsilon = max(0.05, 1.0 - 0.95 * step / (0.7 * steps))
        if rng.random() < epsilon:
            action = int(rng.integers(2))
        else:
            with torch.no_grad():
                inputs = torch.as_tensor(state, device=device).unsqueeze(0)
                action = int(online(inputs).argmax(dim=1).item())

        next_state, reward, done, _ = env.step(action)
        # A randomly sampled episode ending inside train is a time limit.
        # Keep bootstrapping there because the next state is still observable.
        terminal = done and env.i == run_end
        replay.add(state, action, reward, next_state, terminal)
        state = next_state
        reward_total += reward
        reward_count += 1

        if replay.count >= LEARNING_STARTS and step % UPDATE_EVERY == 0:
            states, actions, rewards, next_states, terminals = replay.sample(rng, device)
            prediction = online(states).gather(1, actions[:, None]).squeeze(1)
            future = bootstrap_values(online, target, next_states, method)
            expected = rewards + DISCOUNT * (1.0 - terminals) * future
            loss = nn.functional.smooth_l1_loss(prediction, expected)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(online.parameters(), 10.0)
            optimizer.step()

        if step % TARGET_SYNC_EVERY == 0:
            target.load_state_dict(online.state_dict())

        if step % validation_interval == 0 or step == steps:
            validation = evaluate(online, validation_env, val, momentum, device)
            validation_metrics = metrics(validation)
            score = float(validation.reward.sum())
            log.append(
                {
                    "step": step,
                    "train_reward_mean": reward_total / reward_count,
                    "val_reward": score,
                    "val_return": validation_metrics["return"],
                    "val_sharpe": validation_metrics["sharpe"],
                    "val_mdd": validation_metrics["mdd"],
                }
            )
            reward_total = 0.0
            reward_count = 0
            if score > best_score:
                best_score = score
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in online.state_dict().items()}

    torch.save(
        {
            "state_dict": best_state,
            "algorithm": method,
            "risk": risk,
            "seed": seed,
            "best_step": best_step,
            "validation_reward": best_score,
            "fee": env.fee,
            "state_size": STATE_SIZE,
        },
        path,
    )
    return pd.DataFrame(log), best_step


def ci(series):
    values = series.dropna().to_numpy(dtype=float)
    n = len(values)
    if not n:
        return np.nan, np.nan, np.nan, n
    mean = float(values.mean())
    if n == 1:
        return mean, np.nan, np.nan, n
    sd = float(values.std(ddof=1))
    half = float(student_t.ppf(0.975, n - 1) * sd / math.sqrt(n))
    return mean, sd, half, n


def summarize(result):
    summary = []
    for name, group in result.groupby("method", sort=False):
        row = {"method": name}
        for metric in METRICS:
            mean, sd, half, n = ci(group[metric])
            row.update(
                {
                    f"{metric}_mean": mean,
                    f"{metric}_sd": sd,
                    f"{metric}_ci": half,
                    f"{metric}_ci_low": mean - half,
                    f"{metric}_ci_high": mean + half,
                    f"{metric}_n": n,
                }
            )
        summary.append(row)
    return pd.DataFrame(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024])
    parser.add_argument("--fee", type=float, default=0.001)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--source", default="User-supplied hourly CSV")
    parser.add_argument(
        "--allow-training-gaps",
        action="store_true",
        help="Exclude disrupted training windows. Validation, test, and their lookbacks must be contiguous.",
    )
    args = parser.parse_args()
    if args.demo == bool(args.csv):
        parser.error("Specify exactly one of --csv or --demo.")
    if args.steps < 1000 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use at least 1000 steps and distinct seeds.")
    if any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("Seeds must be integers from 0 to 2**32 - 1.")
    if not 0 <= args.fee < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Use 0 <= fee < 1 and a finite positive learning rate.")

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    df = synthetic() if args.demo else load_data(args.csv, allow_gaps=args.allow_training_gaps)
    features, momentum, split, mean, std = prepare(df)
    runs = decision_runs(features, split["train"])
    training_decisions = sum(right - left for left, right in runs)
    expected_hours = int((df.timestamp.iloc[-1] - df.timestamp.iloc[0]) / pd.Timedelta(hours=1)) + 1
    prices = df.open.to_numpy(dtype=np.float64)
    out = args.out
    checkpoints = out / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    np.savez(out / "normalization.npz", mean=mean, std=std)
    metadata = {
        "demo": args.demo,
        "source": "Artificial series for software checks" if args.demo else args.source,
        "sha256": None if args.demo else hashlib.sha256(args.csv.read_bytes()).hexdigest(),
        "rows": len(df),
        "data_start": df.timestamp.iloc[0].isoformat(),
        "data_end": df.timestamp.iloc[-1].isoformat(),
        "missing_market_hours": expected_hours - len(df),
        "allow_training_gaps": args.allow_training_gaps,
        "steps": args.steps,
        "seeds": args.seeds,
        "fee": args.fee,
        "lr": args.lr,
        "device": str(device),
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "discount": DISCOUNT,
        "architecture": [STATE_SIZE, 128, 64, 2],
        "episode_steps": EPISODE_STEPS,
        "batch_size": BATCH_SIZE,
        "replay_capacity": REPLAY_CAPACITY,
        "learning_starts": LEARNING_STARTS,
        "update_every": UPDATE_EVERY,
        "target_sync_every": TARGET_SYNC_EVERY,
        "validation_interval": max(1000, args.steps // 5),
        "validation_selection": "Max summed method-specific shaped reward; earliest checkpoint on tie",
        "training_contiguous_runs": len(runs),
        "split": {
            name: {
                "start": df.timestamp.iloc[left].isoformat(),
                "end": df.timestamp.iloc[right].isoformat(),
                "decisions": right - left,
            }
            for name, (left, right) in split.items()
        },
    }
    metadata["split"]["train"]["decisions"] = training_decisions
    metadata["split"]["train"]["excluded_clock_decisions"] = (
        int(
            (df.timestamp.iloc[split["train"][1]] - df.timestamp.iloc[split["train"][0]])
            / pd.Timedelta(hours=1)
        )
        - training_decisions
    )
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    logs = []
    trained = []
    for name, (method, risk) in METHODS.items():
        for seed in args.seeds:
            print(f"Training {name}, seed {seed} ({args.steps:,} steps)", flush=True)
            path = checkpoints / f"{name.replace(' ', '_')}_seed{seed}.pt"
            log, best_step = train(
                method,
                risk,
                seed,
                TradingEnv(features, prices, args.fee, risk),
                split["train"],
                split["val"],
                momentum,
                args.steps,
                device,
                path,
                args.lr,
            )
            logs.append(log.assign(method=name, seed=seed))
            trained.append((name, seed, path, best_step))
            print(f"Saved {path.name} at step {best_step:,}", flush=True)
    learning = pd.concat(logs, ignore_index=True)
    learning.to_csv(out / "learning.csv", index=False)

    # Freeze every checkpoint before examining any test metric.
    print("Evaluating all frozen policies on the test split.", flush=True)
    result = []
    curves = []
    test_env = TradingEnv(features, prices, args.fee)
    for name in BASELINES:
        rows = evaluate(None, test_env, split["test"], momentum, device, baseline=name)
        result.append({"method": name, "seed": -1, **metrics(rows)})
        curves.append(rows.assign(method=name, seed=-1))
    for name, seed, path, best_step in trained:
        model = QNet().to(device).eval()
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True)["state_dict"])
        rows = evaluate(model, test_env, split["test"], momentum, device)
        result.append({"method": name, "seed": seed, "best_step": best_step, **metrics(rows)})
        curves.append(rows.assign(method=name, seed=seed))

    result = pd.DataFrame(result)
    curve = pd.concat(curves, ignore_index=True)
    curve.insert(1, "timestamp", df.timestamp.iloc[curve["index"]].to_numpy())
    summary = summarize(result)
    result.to_csv(out / "metrics.csv", index=False)
    curve.to_csv(out / "curves.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)

    from experiment_figures import make_figures

    make_figures(df, split, curve, learning, summary, out / "figures", args.demo)
    selected = ["method"] + [f"{metric}_mean" for metric in METRICS[:-1]]
    print(summary[selected].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
