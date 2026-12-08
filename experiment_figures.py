"""Generate publication-ready charts from saved experiment data."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from scipy.stats import t as student_t

COLORS = {
    "Cash": "#788394",
    "Buy & Hold": "#192B3F",
    "Momentum": "#82511F",
    "DQN": "#0069A6",
    "DDQN": "#0F8272",
    "DDQN risk 5": "#8354A0",
    "DDQN risk 20": "#BE4D3E",
}
INK = "#192B3F"
GRID = "#DCE3EA"


def make_figures(df, split, curves, learning, summary, figure_dir, demo):
    figure_dir.mkdir(parents=True, exist_ok=True)
    suffix = " [synthetic software check]" if demo else ""
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": GRID,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.alpha": 0.75,
            "xtick.color": INK,
            "ytick.color": INK,
            "legend.frameon": False,
            "savefig.facecolor": "white",
        }
    )

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(figure_dir / f"{name}.png", dpi=190, bbox_inches="tight")
        plt.close(fig)

    def date_ticks(ax):
        locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(df.timestamp, df.open, lw=0.8, color=INK)
    fills = {"train": "#1D8296", "val": "#BF8B27", "test": "#8354A0"}
    labels = {"train": "Training", "val": "Validation", "test": "Test"}
    for name, (left, right) in split.items():
        ax.axvspan(
            df.timestamp.iloc[left],
            df.timestamp.iloc[right],
            alpha=0.17,
            color=fills[name],
            label=labels[name],
        )
    date_ticks(ax)
    ax.set(title="BTCUSDT hourly open and chronological partitions" + suffix, ylabel="USDT per BTC")
    ax.legend(ncol=3, loc="upper left")
    save(fig, "data")

    for kind in ("equity", "drawdown"):
        fig, ax = plt.subplots(figsize=(11, 4.8))
        start = split["test"][0]
        for name, group in curves.groupby("method", sort=False):
            equity = group.pivot(index="index", columns="seed", values="equity")
            equity.loc[start] = 1.0
            equity.sort_index(inplace=True)
            data = equity if kind == "equity" else equity / equity.cummax() - 1.0
            ax.plot(
                df.timestamp.iloc[data.index],
                data.mean(axis=1),
                label=name,
                color=COLORS[name],
                lw=1.25,
                ls="--" if name == "Cash" else "-",
            )
        title = "Test equity" if kind == "equity" else "Test drawdown"
        ylabel = "Equity (initial = 1)" if kind == "equity" else "Drawdown from prior peak"
        ax.set(title=title + " · RL seed means" + suffix, ylabel=ylabel)
        if kind == "drawdown":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        date_ticks(ax)
        ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.11), fontsize=9)
        save(fig, kind)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, metric, ylabel in (
        (axes[0], "train_reward_mean", "Mean shaped reward per step"),
        (axes[1], "val_return", "Validation cumulative net return"),
    ):
        for name, group in learning.groupby("method", sort=False):
            data = group.pivot(index="step", columns="seed", values=metric)
            mean = data.mean(axis=1)
            count = data.count(axis=1)
            half = data.std(axis=1) * student_t.ppf(0.975, count - 1) / np.sqrt(count)
            ax.plot(data.index, mean, label=name, color=COLORS[name], marker="o", ms=3)
            ax.fill_between(
                data.index,
                (mean - half).to_numpy(),
                (mean + half).to_numpy(),
                color=COLORS[name],
                alpha=0.11,
            )
        ax.axhline(0, color="#8993A1", lw=0.75)
        ax.set(xlabel="Environment steps", ylabel=ylabel)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].legend(loc="best", fontsize=9)
    fig.suptitle("Training and validation · means and pointwise 95% seed intervals" + suffix)
    save(fig, "learning")

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2))
    names = summary.method.to_list()
    colors = [COLORS[name] for name in names]
    labels = [
        ("return", "Cumulative net return", True),
        ("sharpe", "Annualized Sharpe", False),
        ("mdd", "Maximum drawdown", True),
        ("volatility", "Annualized volatility", True),
        ("turnover", "Mean hourly turnover", True),
    ]
    for ax, (metric, title, as_percent) in zip(axes.flat, labels):
        mean = summary[f"{metric}_mean"].to_numpy()
        half = summary[f"{metric}_ci"].fillna(0).to_numpy()
        ax.axvline(0, color="#8993A1", lw=0.75)
        ax.barh(names, np.nan_to_num(mean), color=colors, xerr=half, capsize=3, alpha=0.9)
        for i in np.flatnonzero(np.isnan(mean)):
            ax.annotate("N/A", (0, i), xytext=(4, 0), textcoords="offset points", va="center")
        ax.set_title(title)
        ax.invert_yaxis()
        if as_percent:
            ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", visible=False)
    axes.flat[-1].axis("off")
    fig.suptitle("Held-out strategy comparison · 95% seed intervals for RL" + suffix)
    save(fig, "comparison")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.3))
    names = ["DDQN", "DDQN risk 5", "DDQN risk 20"]
    ablation = summary.set_index("method").loc[names]
    for ax, metric, title in (
        (axes[0], "return", "Cumulative net return"),
        (axes[1], "mdd", "Maximum drawdown"),
    ):
        ax.axhline(0, color="#8993A1", lw=0.75)
        ax.bar(
            ["0", "5", "20"],
            ablation[f"{metric}_mean"],
            yerr=ablation[f"{metric}_ci"].fillna(0),
            color=[COLORS[name] for name in names],
            capsize=4,
        )
        ax.set(xlabel="Downside penalty coefficient λ", title=title)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="x", visible=False)
    fig.suptitle("Double DQN reward ablation · means and 95% seed intervals" + suffix)
    save(fig, "ablation")
