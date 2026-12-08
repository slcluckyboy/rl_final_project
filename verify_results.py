"""Recompute the delivered BTCUSDT backtest from raw bars and saved weights."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import t as student_t

from experiment import QNet


def replay_prices(opens, actions, fee):
    turnover = np.abs(np.diff(actions, prepend=0))
    market_growth = opens[1:] / opens[:-1]
    net = (1 - fee * turnover) * np.where(actions == 1, market_growth, 1) - 1
    wealth = np.cumprod(1 + net)
    return net, wealth, turnover


def predict_actions(checkpoint, features):
    model = QNet()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    scores = []
    with torch.inference_mode():
        for position in (0, 1):
            states = np.column_stack((features, np.full(len(features), position, dtype=np.float32)))
            scores.append(model(torch.from_numpy(states)).numpy())
    actions = np.empty(len(features), dtype=int)
    current = 0
    for i in range(len(features)):
        current = int(np.argmax(scores[current][i]))
        actions[i] = current
    return actions


def feature_matrix(data):
    closes = np.log(data["close"].to_numpy())
    history = sliding_window_view(closes, 25)[:-1]
    returns = np.diff(history, axis=1)
    return np.column_stack(
        (returns[:, ::-1], returns.std(axis=1, ddof=1), returns.sum(axis=1),
         np.log1p(data["volume"].to_numpy()[24:-1]))
    )


def verify(data_path, results):
    manifest = json.loads(data_path.with_suffix(".audit.json").read_text())
    meta = json.loads((results / "metadata.json").read_text())
    digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
    assert not meta["demo"] and digest == manifest["data_sha256"] == meta["sha256"]
    candles = pd.read_csv(data_path)
    timestamps = pd.DatetimeIndex(pd.to_datetime(candles.pop("timestamp"), utc=True))
    assert timestamps.is_unique and timestamps.is_monotonic_increasing
    assert len(candles) == manifest["rows"] == meta["rows"]
    assert np.isfinite(candles.to_numpy()).all()
    assert candles["low"].gt(0).all() and candles["volume"].ge(0).all()
    assert candles[["open", "close"]].min(axis=1).ge(candles["low"]).all()
    assert candles[["open", "close"]].max(axis=1).le(candles["high"]).all()

    full_calendar = pd.date_range(manifest["first_bar_open"], manifest["last_bar_open"], freq="h")
    missing = full_calendar.difference(timestamps)
    assert missing.equals(pd.DatetimeIndex(pd.to_datetime(manifest["missing_timestamps"], utc=True)))
    assert len(missing) == meta["missing_market_hours"]
    candles.index = timestamps
    hourly = candles.reindex(full_calendar)
    features = feature_matrix(hourly)
    feature_times = full_calendar[25:]
    opens = hourly["open"].to_numpy()
    train_eligible = (
        (feature_times[:-1] < pd.Timestamp(meta["split"]["train"]["end"]))
        & np.isfinite(features[:-1]).all(axis=1)
        & np.isfinite(features[1:]).all(axis=1)
        & np.isfinite(opens[25:-1])
        & np.isfinite(opens[26:])
    )
    fit = features[:-1][train_eligible]
    assert len(fit) == meta["split"]["train"]["decisions"]
    sigma = fit.std(axis=0)
    sigma[sigma < 1e-12] = 1
    with np.load(results / "normalization.npz") as scaler:
        np.testing.assert_allclose(scaler["mean"], fit.mean(axis=0), rtol=2e-10, atol=1e-12)
        np.testing.assert_allclose(scaler["std"], sigma, rtol=2e-10, atol=1e-12)
        scaled = np.clip((features - scaler["mean"]) / scaler["std"], -10, 10).astype(np.float32)
    print(f"Verified source hash, {len(candles):,} OHLCV rows, {len(missing)} gaps, and scaler across {len(fit):,} training decisions.")

    validation = meta["split"]["val"]
    test = meta["split"]["test"]
    val_features = (feature_times >= validation["start"]) & (feature_times < validation["end"])
    test_features = (feature_times >= test["start"]) & (feature_times < test["end"])
    val_opens = hourly.loc[validation["start"]:validation["end"], "open"].to_numpy()
    test_opens = hourly.loc[test["start"]:test["end"], "open"].to_numpy()
    assert len(val_opens) - 1 == validation["decisions"] == int(val_features.sum())
    assert len(test_opens) - 1 == test["decisions"] == int(test_features.sum())
    assert validation["end"] < test["start"]
    metrics = pd.read_csv(results / "metrics.csv")
    summary = pd.read_csv(results / "summary.csv").set_index("method")
    curves = pd.read_csv(results / "curves.csv")
    learning = pd.read_csv(results / "learning.csv")
    fee = meta["fee"]
    baselines = {
        "Cash": np.zeros(test_features.sum(), dtype=int),
        "Buy & Hold": np.ones(test_features.sum(), dtype=int),
        "Momentum": (features[test_features, 25] > 0).astype(int),
    }
    methods = {"DQN": ("dqn", 0), "DDQN": ("ddqn", 0), "DDQN risk 5": ("ddqn", 5), "DDQN risk 20": ("ddqn", 20)}
    expected = {(method, seed) for method in methods for seed in meta["seeds"]}
    expected.update((baseline, -1) for baseline in baselines)
    assert len(metrics) == len(expected) and set(zip(metrics.method, metrics.seed)) == expected
    assert len(curves) == len(metrics) * test["decisions"]
    assert len(list((results / "checkpoints").glob("*.pt"))) == len(methods) * len(meta["seeds"])
    for _, row in metrics.iterrows():
        name, seed = row["method"], row["seed"]
        if name in baselines:
            actions = baselines[name]
        else:
            model_path = results / "checkpoints" / f"{name.replace(' ', '_')}_seed{seed}.pt"
            checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
            algorithm, risk = methods[name]
            assert (checkpoint["algorithm"], checkpoint["risk"], checkpoint["seed"]) == (algorithm, risk, seed)
            candidates = learning[(learning.method == name) & (learning.seed == seed)].sort_values("step")
            assert candidates["step"].tolist() == list(range(meta["validation_interval"], meta["steps"] + 1, meta["validation_interval"]))
            best = candidates.loc[candidates["val_reward"].idxmax()]
            assert checkpoint["best_step"] == row["best_step"] == best["step"]
            val_actions = predict_actions(checkpoint, scaled[val_features])
            net, _, _ = replay_prices(val_opens, val_actions, fee)
            score = 100 * np.sum(np.log1p(net) - risk * np.minimum(net, 0) ** 2)
            np.testing.assert_allclose([checkpoint["validation_reward"], best["val_reward"]], score, atol=2e-9)
            actions = predict_actions(checkpoint, scaled[test_features])

        curve = curves[(curves.method == name) & (curves.seed == seed)]
        net, wealth, turnover = replay_prices(test_opens, actions, fee)
        observed_marks = pd.DatetimeIndex(pd.to_datetime(curve["timestamp"], utc=True))
        expected_marks = hourly.loc[test["start"]:test["end"]].index[1:]
        assert observed_marks.equals(expected_marks)
        np.testing.assert_array_equal(curve["position"], actions)
        np.testing.assert_allclose(curve["equity"], wealth, rtol=2e-12)
        np.testing.assert_allclose(curve["net"], net, atol=1e-15)
        np.testing.assert_allclose(curve["turnover"], turnover)
        initial_and_wealth = np.r_[1, wealth]
        std = net.std(ddof=1)
        expected_metrics = {
            "return": wealth[-1] - 1,
            "sharpe": np.sqrt(8760) * net.mean() / std if std > 1e-12 else np.nan,
            "mdd": 1 - (initial_and_wealth / np.maximum.accumulate(initial_and_wealth)).min(),
            "volatility": np.sqrt(8760) * std,
            "turnover": turnover.mean(),
            "exposure": actions.mean(),
        }
        for measure, value in expected_metrics.items():
            np.testing.assert_allclose(row[measure], value, atol=2e-12)

    for name, group in metrics.groupby("method"):
        for measure in expected_metrics:
            values = group[measure].dropna()
            n = len(values)
            sd = values.std(ddof=1)
            mean = values.mean()
            half = student_t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
            fields = ["mean", "sd", "ci", "ci_low", "ci_high", "n"]
            actual = [summary.loc[name, f"{measure}_{field}"] for field in fields]
            np.testing.assert_allclose(actual, [mean, sd, half, mean - half, mean + half, n], atol=2e-12)
    print(f"Verified all {len(metrics)} policy paths on {test['decisions']:,} test steps each, "
          "12 checkpoint selections via validation scores, and all reported means, SDs and 95% CIs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/btcusdt_1h.csv"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    verify(args.data, args.results)


if __name__ == "__main__":
    main()
