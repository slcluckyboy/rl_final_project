"""Reprice frozen BTCUSDT policies on the existing validation and test periods."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
import torch

from experiment import BASELINES, HOURS_PER_YEAR, METHODS
from verify_results import feature_matrix, predict_actions


FEES = (0.0, 0.00025, 0.0005, 0.001, 0.002)
PAIRS = (("DDQN", "DQN"), ("DDQN risk 5", "DDQN"), ("DDQN risk 20", "DDQN"))
SPLITS = {"validation": "val", "test": "test"}
REFERENCE_METRICS = {
    "return": "net_return",
    "sharpe": "sharpe",
    "mdd": "mdd",
    "volatility": "volatility",
    "turnover": "turnover",
    "exposure": "exposure",
}


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def build_periods(data_path, results, meta):
    if meta["demo"] or sha256(data_path) != meta["sha256"]:
        raise ValueError("The data hash must match the formal real-data experiment.")
    raw = pd.read_csv(data_path, index_col="timestamp")
    raw.index = pd.to_datetime(raw.index, utc=True)
    calendar = pd.date_range(raw.index[0], raw.index[-1], freq="h")
    candles = raw.reindex(calendar)
    features = feature_matrix(candles)
    feature_times = calendar[25:]
    with np.load(results / "normalization.npz") as scaler:
        scaled = np.clip((features - scaler["mean"]) / scaler["std"], -10, 10).astype(np.float32)
    periods = {}
    for split, key in SPLITS.items():
        bounds = meta["split"][key]
        first, last = (pd.Timestamp(bounds[label]) for label in ("start", "end"))
        selected = (feature_times >= first) & (feature_times < last)
        marks = candles.loc[first:last, "open"]
        if len(marks) - 1 != bounds["decisions"] or selected.sum() != bounds["decisions"]:
            raise ValueError(f"{split} decision count does not match formal metadata.")
        if not np.isfinite(scaled[selected]).all() or not np.isfinite(marks).all():
            raise ValueError(f"{split} contains a gap or incomplete feature window.")
        periods[split] = {
            "features": scaled[selected],
            "momentum": features[selected, 25],
            "market_growth": marks.iloc[1:].to_numpy() / marks.iloc[:-1].to_numpy(),
            "marks": marks.index[1:],
        }
    return periods


def reprice_path(actions, market_growth, fee):
    """Use identical actions across fee scenarios and charge once per switch."""
    switches = np.abs(np.diff(actions, prepend=0))
    gross_growth = np.where(actions == 1, market_growth, 1.0)
    fee_growth = 1.0 - fee * switches
    net_growth = gross_growth * fee_growth
    wealth = np.r_[1.0, np.cumprod(net_growth)]
    net = net_growth - 1.0
    hourly_sd = net.std(ddof=1)
    gross_log = float(np.log(gross_growth).sum())
    fee_log = float(np.log1p(-fee * switches).sum())
    net_log = float(np.log(net_growth).sum())
    gross_return = float(np.expm1(gross_log))
    net_return = float(wealth[-1] - 1.0)
    fee_factor = float(np.exp(fee_log))
    exposure = float(actions.mean())
    exposure_scaled_market_log = exposure * float(np.log(market_growth).sum())
    np.testing.assert_allclose(net_log, gross_log + fee_log, atol=2e-12, rtol=0)
    np.testing.assert_allclose(1.0 + net_return, (1.0 + gross_return) * fee_factor, atol=2e-12, rtol=0)
    if fee == 0.0:
        np.testing.assert_allclose(net_return, gross_return, atol=2e-12, rtol=0)
    summary = {
        "gross_return": gross_return,
        "fee_drag": gross_return - net_return if fee else 0.0,
        "net_return": net_return,
        "gross_log": gross_log,
        "fee_log": fee_log,
        "net_log": net_log,
        "fee_factor": fee_factor,
        "mdd": float(np.max(1 - wealth / np.maximum.accumulate(wealth))),
        "sharpe": float(net.mean() * np.sqrt(HOURS_PER_YEAR) / hourly_sd) if hourly_sd > 1e-12 else np.nan,
        "volatility": float(hourly_sd * np.sqrt(HOURS_PER_YEAR)),
        "exposure": exposure,
        "turnover": float(switches.mean()),
        "switches": int(switches.sum()),
        "exposure_scaled_market_log": exposure_scaled_market_log,
        "timing_log": gross_log - exposure_scaled_market_log,
    }
    path = {"net": net, "equity": wealth[1:], "turnover": switches, "position": actions}
    return summary, path


def t_statistics(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    mean = values.mean() if n else np.nan
    sd = values.std(ddof=1) if n > 1 else np.nan
    half = float(student_t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else np.nan
    return {"mean": mean, "sd": sd, "ci": half, "ci_low": mean - half, "ci_high": mean + half, "n": n}


def summarize(runs):
    rows = []
    measures = [
        "gross_return", "fee_drag", "net_return", "gross_log", "fee_log", "net_log",
        "fee_factor", "mdd", "sharpe", "volatility", "exposure", "turnover", "switches",
        "exposure_scaled_market_log", "timing_log",
    ]
    for (split, method, fee), group in runs.groupby(["split", "method", "fee"], sort=False):
        row = {"split": split, "method": method, "fee": fee, "fee_bps": fee * 10000}
        for measure in measures:
            row.update({f"{measure}_{key}": value for key, value in t_statistics(group[measure]).items()})
        rows.append(row)
    return pd.DataFrame(rows)


def paired_differences(runs, seeds):
    rows = []
    for (split, fee), group in runs.groupby(["split", "fee"], sort=False):
        group = group.set_index(["method", "seed"])
        for left, right in PAIRS:
            for metric in ("net_return", "mdd"):
                differences = (group.loc[left, metric] - group.loc[right, metric]).loc[seeds]
                rows.append({
                    "split": split,
                    "fee": fee,
                    "fee_bps": fee * 10000,
                    "comparison": f"{left} minus {right}",
                    "metric": metric,
                    **t_statistics(differences),
                    **{f"seed_{seed}": differences.loc[seed] for seed in seeds},
                })
    return pd.DataFrame(rows)


def load_checkpoint(results, name, seed, meta):
    path = results / "checkpoints" / f"{name.replace(' ', '_')}_seed{seed}.pt"
    weights = torch.load(path, map_location="cpu", weights_only=True)
    algorithm, risk = METHODS[name]
    if (weights["seed"], weights["algorithm"], weights["risk"], weights["fee"]) != (seed, algorithm, risk, meta["fee"]):
        raise ValueError(f"Unexpected configuration in {path}.")
    return weights


def verify_reference(period, summary, path, formal_path, formal_metrics):
    marks = pd.DatetimeIndex(pd.to_datetime(formal_path["timestamp"], utc=True))
    if not marks.equals(period["marks"]):
        raise ValueError("Reference timestamps do not match the formal test period.")
    for key in ("position", "turnover"):
        np.testing.assert_array_equal(formal_path[key], path[key])
    for key in ("net", "equity"):
        np.testing.assert_allclose(formal_path[key], path[key], atol=2e-12, rtol=2e-12)
    for key, summary_name in REFERENCE_METRICS.items():
        np.testing.assert_allclose(formal_metrics[key], summary[summary_name], atol=2e-12, rtol=2e-12)


def collect_runs(data_path, results, meta, learning):
    periods = build_periods(data_path, results, meta)
    formal_metrics = pd.read_csv(results / "metrics.csv").set_index(["method", "seed"])
    formal_curves = pd.read_csv(results / "curves.csv").groupby(["method", "seed"], sort=False)
    runs = []
    for name in (*BASELINES, *METHODS):
        for seed in meta["seeds"] if name in METHODS else (-1,):
            weights = load_checkpoint(results, name, seed, meta) if name in METHODS else None
            best_step = int(weights["best_step"]) if weights is not None else None
            if weights is not None:
                candidates = learning[(learning["method"] == name) & (learning["seed"] == seed)]
                best = candidates.sort_values(["val_reward", "step"], ascending=[False, True]).iloc[0]
                if best_step != best["step"] or best_step != formal_metrics.loc[(name, seed), "best_step"]:
                    raise ValueError("Saved selected step disagrees with the validation record.")
            for split, period in periods.items():
                if weights is not None:
                    actions = predict_actions(weights, period["features"])
                elif name == "Momentum":
                    actions = (period["momentum"] > 0).astype(int)
                else:
                    actions = np.full(len(period["marks"]), int(name == "Buy & Hold"))
                split_rows = []
                for fee in FEES:
                    summary, path = reprice_path(actions, period["market_growth"], fee)
                    if fee == meta["fee"] and split == "test":
                        verify_reference(
                            period, summary, path, formal_curves.get_group((name, seed)),
                            formal_metrics.loc[(name, seed)],
                        )
                    elif fee == meta["fee"] and weights is not None:
                        net = path["net"]
                        score = 100 * np.sum(np.log1p(net) - weights["risk"] * np.minimum(net, 0) ** 2)
                        np.testing.assert_allclose([weights["validation_reward"], best["val_reward"]], score, atol=2e-9)
                        np.testing.assert_allclose(best["val_return"], summary["net_return"], atol=2e-12)
                    split_rows.append({
                        "split": split,
                        "method": name,
                        "seed": seed,
                        "fee": fee,
                        "fee_bps": fee * 10000,
                        "best_step": best_step,
                        **summary,
                    })
                values = pd.DataFrame(split_rows)
                if (np.diff(values["net_return"]) > 2e-12).any():
                    raise ValueError("Net return increased as the fee rose for fixed actions.")
                if values["exposure"].nunique() != 1 or values["switches"].nunique() != 1:
                    raise ValueError("Exposure or switch count changed across the fee scenarios.")
                runs.extend(split_rows)
    return pd.DataFrame(runs)


def validation_progress(learning, meta):
    by_method = learning.groupby(["method", "step"], sort=False)
    progress = by_method.agg(
        net_return_mean=("val_return", "mean"),
        net_return_min=("val_return", "min"),
        net_return_max=("val_return", "max"),
        train_reward_mean=("train_reward_mean", "mean"),
        negative_runs=("val_return", lambda values: values.lt(0).sum()),
        n=("val_return", "size"),
    ).reset_index()
    winners = learning.sort_values(["val_reward", "step"], ascending=[False, True]).drop_duplicates(["method", "seed"])
    net_winners = learning.sort_values(["val_return", "step"], ascending=[False, True]).drop_duplicates(["method", "seed"])
    matched = winners.merge(net_winners, on=["method", "seed"], suffixes=("_risk", "_net"))
    diagnostics = {
        "checkpoint_evaluations": len(learning),
        "negative_checkpoint_evaluations": int(learning["val_return"].lt(0).sum()),
        "min_logged_net_return": float(learning["val_return"].min()),
        "max_logged_net_return": float(learning["val_return"].max()),
        "winners_at_final_step": int(winners["step"].eq(meta["steps"]).sum()),
        "winners_with_same_net_return_selection": int(matched["step_risk"].eq(matched["step_net"]).sum()),
        "validation_checkpoints": sorted(int(step) for step in learning["step"].unique()),
    }
    return progress, diagnostics


def save_figures(summary, progress, out):
    from experiment_figures import COLORS, plt
    from matplotlib.ticker import PercentFormatter

    out.mkdir()
    plt.rcParams.update({
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.2,
    })

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), sharey=True)
    for axis, split, title in zip(axes, SPLITS, ("2024 validation", "2025 test")):
        for name in (*BASELINES, *METHODS):
            subset = summary[(summary["split"] == split) & (summary["method"] == name)]
            axis.plot(subset["fee_bps"], subset["net_return_mean"], color=COLORS[name],
                      label=name, marker="o", linewidth=1.5, markersize=3.4)
        axis.set(title=title, xlabel="One-way fee per switch (bp)", xticks=(0, 2.5, 5, 10, 20))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylabel("Mean cumulative net return")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.savefig(out / "fee_sensitivity.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    names = ["DDQN", "DDQN risk 5", "DDQN risk 20"]
    for axis, split, title in zip(axes, SPLITS, ("2024 validation", "2025 test")):
        selection = summary[(summary["split"] == split) & (summary["fee"] == 0.001)].set_index("method").loc[names]
        ticks = np.arange(len(names))
        axis.bar(ticks - 0.18, selection["exposure_mean"], width=0.34, color="#0F8272", label="BTC exposure")
        axis.bar(ticks + 0.18, selection["turnover_mean"], width=0.34, color="#82511F", label="Switch rate")
        axis.set(title=title, xlabel="Downside penalty", xticks=ticks,
                 xticklabels=("λ=0", "λ=5", "λ=20"), ylim=(0, 0.66))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylabel("Mean share of hourly decisions")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "risk_behavior.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8.2, 4.0))
    for name in METHODS:
        subset = progress[progress["method"] == name]
        axis.plot(subset["step"], subset["net_return_mean"], color=COLORS[name],
                  label=name, marker="o", linewidth=1.5, markersize=4)
    axis.axhline(0, linewidth=1, color=COLORS["Cash"], linestyle="--", label="Cash")
    axis.set(xlabel="Training environment steps", ylabel="Mean validation net return",
             title="2024 validation returns at the logged checkpoints")
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.savefig(out / "validation_progress.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/btcusdt_1h.csv"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must identify a new directory so existing artifacts remain intact.")
    meta = json.loads((args.results / "metadata.json").read_text())
    if meta["fee"] not in FEES:
        parser.error("The formal fee must be one of the supplement scenario rates.")
    learning = pd.read_csv(args.results / "learning.csv")
    torch.set_num_threads(1)
    runs = collect_runs(args.data, args.results, meta, learning)
    summary = summarize(runs)
    paired = paired_differences(runs, meta["seeds"])
    progress, diagnostics = validation_progress(learning, meta)
    print(f"Verified {len(runs) // (len(FEES) * len(SPLITS))} frozen policies against the formal test paths.")
    print(f"Five fee scenarios across both splits yielded {len(runs)} per-policy rows and {len(paired)} paired estimates.")
    print("Verified additive log P&L, multiplicative wealth and fee monotonicity.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as directory:
        staged = Path(directory) / "supplement"
        staged.mkdir()
        runs.to_csv(staged / "fee_runs.csv", index=False)
        summary.to_csv(staged / "fee_summary.csv", index=False)
        paired.to_csv(staged / "paired_risk.csv", index=False)
        progress.to_csv(staged / "validation_progress.csv", index=False)
        (staged / "metadata.json").write_text(json.dumps({
            "market_sha256": meta["sha256"],
            "reference_fee": meta["fee"],
            "fee_rates": FEES,
            "seeds": meta["seeds"],
            "periods": {split: meta["split"][key] for split, key in SPLITS.items()},
            "inference_only": True,
            "method": "Execute each frozen policy once per split then reprice the same actions at all fees.",
            "fee_drag_definition": "Gross cumulative simple return minus net cumulative simple return.",
            "timing_log_definition": "Gross log return minus exposure share times the buy-and-hold market log return.",
            "validation": diagnostics,
        }, indent=2) + "\n")
        save_figures(summary, progress, staged / "figures")
        staged.rename(args.out)


if __name__ == "__main__":
    main()
