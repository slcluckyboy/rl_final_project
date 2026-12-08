# Risk-Aware Deep Reinforcement Learning for Cryptocurrency Trading

This project tests whether downside-risk reward shaping improves a Double DQN policy for hourly BTC/USDT spot trading after transaction costs. A custom environment makes trading sequential because the current position affects the cost of the next action. The experiment compares DQN and Double DQN with cash, buy-and-hold, and 24-hour time-series momentum.

[English PowerPoint report](report/final_project.pptx) · [Per-seed results](results/metrics.csv) · [Summary, standard deviations and 95% confidence intervals](results/summary.csv) · [Experiment settings](results/metadata.json)

## Results on the 2025 test set

All strategies start in cash with unit wealth and pay a 0.10% fee per full position switch. RL rows are means across seeds 42, 123, and 2024. Drawdown is a positive loss magnitude, volatility is annualized, and turnover is average full-position switches per hour.

| Strategy | Cumulative net return | Sharpe | Max drawdown | Volatility | Hourly turnover |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cash only | 0.00% | N/A | 0.00% | 0.00% | 0.00% |
| Buy and hold | −6.34% | 0.075 | 34.76% | 44.44% | 0.011% |
| 24-hour momentum | −69.73% | −3.840 | 71.02% | 29.95% | 10.00% |
| DQN, λ=0 | −69.47% | −4.406 | 70.52% | 26.89% | 14.42% |
| Double DQN, λ=0 | −57.15% | −3.069 | 60.88% | 27.76% | 11.01% |
| Double DQN, λ=5 | −46.96% | −2.349 | 55.26% | 27.07% | 11.10% |
| Double DQN, λ=20 | −44.49% | −3.121 | 52.67% | 20.43% | 11.42% |

Cash had the highest cumulative return. Every learned strategy underperformed buy-and-hold at the original fee. Within Double DQN, λ=20 had the highest mean cumulative return, lowest mean maximum drawdown and lowest annualized volatility. λ=5 had the highest mean Sharpe among the RL runs.

## Frozen-policy fee sensitivity

The saved checkpoints and training scaler generate the same greedy actions for each one-way fee. The five scenarios reprice those actions over the same hourly opens. The states and policies have no fee or equity input. The original 0.10% run is the reference, and the supplementary replay reproduces its positions and metrics. The alternative fees measure the realized cost exposure of those policies and are hypothetical for the two periods.

| Strategy | 0% | 0.025% | 0.05% | 0.10% | 0.20% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cash only | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Buy and hold | −6.25% | −6.27% | −6.30% | −6.34% | −6.44% |
| 24-hour momentum | −27.29% | −41.59% | −53.08% | −69.73% | −87.41% |
| DQN, λ=0 | +4.02% | −23.77% | −43.97% | −69.47% | −90.66% |
| Double DQN, λ=0 | +6.97% | −15.14% | −32.55% | −57.15% | −82.36% |
| Double DQN, λ=5 | +28.61% | +2.45% | −18.06% | −46.96% | −76.77% |
| Double DQN, λ=20 | +41.82% | +10.61% | −12.91% | −44.49% | −75.15% |

The table reports 2025 cumulative returns after each fee, averaged across three seeds for RL. For each path, gross wealth compounds the chosen BTC exposures. The fee multiplier is `(1 − fee)^switches`, and net wealth is gross wealth times that multiplier. Thus `log(net wealth) = log(gross wealth) + switches × log(1 − fee)`. Fee drag in percentage points is gross simple return minus net simple return, calculated on each path and then averaged. Averaging simple returns and averaging log returns are separate operations.

| Double DQN | Long exposure | Hourly switches | Mean switches | Gross return | Fee drag at 0.10% | Net return at 0.10% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| λ=0 | 49.60% | 11.01% | 964.7 | +6.97% | 64.12 pp | −57.15% |
| λ=5 | 46.75% | 11.10% | 972.7 | +28.61% | 75.57 pp | −46.96% |
| λ=20 | 21.66% | 11.42% | 1,000.3 | +41.82% | 86.31 pp | −44.49% |

At λ=20, the mean log decomposition is +0.2783 gross, −1.0008 from fees and −0.7225 net. Higher λ coincided with less BTC exposure and slightly more switching in the 2025 test. At 0.05% every RL group had a negative mean return. This exercise covers one asset and exchange with idealized hourly fills and no separate spread, slippage or impact.

## Validation and training adequacy

All 60 logged 2024 validation evaluations lost money after the original 0.10% fee. Net returns ranged from −86.32% to −42.15%. Each of the 12 selected checkpoints had positive gross return in frozen replay. The four group mean returns ranged from +32.24% to +66.22% before fees and from −64.45% to −57.59% after fees. The learned groups averaged 1,280 to 1,523 full switches. Mean fee contributions of −1.281 to −1.524 log wealth exceeded mean gross log gains of +0.271 to +0.480. Buy and hold returned +120.88% after its single entry fee, cash returned 0%, and momentum returned −39.22%. The decomposition explains the losses on the selected action paths. The earlier checkpoint weights were not retained, so the same decomposition is available only for the selected weights.

At 24,000 and 30,000 steps, mean validation returns across all runs were −66.56% and −68.45%. Three runs selected the final checkpoint. The five validation snapshots do not establish convergence or demonstrate that a longer budget would improve returns. Ranking the five logged candidates by unshaped validation return gives the same 12 selections as the original shaped criterion. The project retains the preselected 30,000-step budget and all existing weights.

## Matched-seed risk ablation

The comparison below uses the same three seeds, the 2025 test period and the original 0.10% fee. Differences are measured within each matching seed and summarized with two-sided 95% Student-t intervals (two degrees of freedom). Maximum drawdown is expressed as a positive loss magnitude.

| Comparison | Net return difference (95% CI) | Maximum drawdown difference (95% CI) |
| --- | ---: | ---: |
| λ=5 minus λ=0 | +10.20 pp [−15.22, +35.62] | −5.61 pp [−13.76, +2.54] |
| λ=20 minus λ=0 | +12.66 pp [−12.65, +37.98] | −8.21 pp [−21.75, +5.34] |

All four intervals include zero. They describe training-seed variability on a shared market path, with limited precision at three observations. Some marginal Student-t intervals extend beyond the feasible metric range. They are unbounded approximations rather than forecast ranges. Fee-specific paired comparisons are exploratory and have no multiple-comparison adjustment.

## Reproduce the experiment

Use Python 3.12. The delivery run used native arm64 Python 3.12.16 and PyTorch 2.15.0 on an Apple M1 CPU, with one PyTorch thread. Run from the project root. Use your Python 3.12 executable name in the first command if it differs. If you are using the prepared `.venv`, skip the two setup commands.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
test -f data/btcusdt_1h.csv || .venv/bin/python download_data.py
.venv/bin/python verify_results.py
.venv/bin/python supplement.py --out .scratch/supplement_reproduction
```

These verification and replay commands use the delivered checkpoints. Use a fresh output directory for each replay. The original results are under `results/` and the included supplemental outputs are under `supplement/`.

For an optional full training reproduction, select a fresh directory. The following commands train from scratch and verify the new run.

```bash
OUT=.scratch/training_reproduction bash run_real.sh
.venv/bin/python verify_results.py --results .scratch/training_reproduction
```

A different contiguous BTCUSDT CSV can be passed as the first argument to `run_real.sh`. The input must contain `timestamp,open,close,volume`. Timestamp denotes each candle's UTC open and accepts ISO 8601 or Unix seconds, milliseconds or microseconds. The default Binance path uses explicit gap handling for the audited training dataset. With any other audited gapped file, call `experiment.py` directly with `--allow-training-gaps`.

The formal result used 30,000 steps per run across four configurations and three seeds, or 360,000 environment steps in total. The [training log](logs/formal_training.log) records the checkpoints and wall time. The [real-data smoke log](logs/real_data_smoke.log) records the preceding 1,000-step test of each configuration on July–August 2020 data. Those smoke values have no role in the reported 2025 comparison.

## Market data and temporal split

The downloader fetches official Binance Vision monthly BTCUSDT Spot 1h kline archives, verifies each ZIP against its archive checksum, checks hourly open and close timestamps and OHLCV consistency, then writes the UTC CSV and its audit manifest. Binance Spot switches from millisecond to microsecond timestamps in January 2025. [Binance Public Data documentation](https://github.com/binance/binance-public-data#spot)

The [data audit](data/btcusdt_1h.audit.json) records 72 verified monthly archives and 16 verified daily archives checked for missing or incomplete hours. The resulting CSV has 52,569 complete bars, zero duplicate timestamps, and zero missing or invalid OHLCV values in the retained rows. Across 52,608 expected hours, 31 bars were absent and 8 had an early close timestamp. The missing and partial bars all occurred in training and no prices were imputed. Each post-gap state needs 25 completed, consecutive candles before it becomes eligible again. An episode stops before it would cross a gap. The monthly archives are the primary source. The daily archive shows an earlier close for 2020-12-21 13:00 UTC and a different volume for 2021-12-24 03:00 UTC. The primary monthly values are retained at both training timestamps.

| Partition | Dates (UTC) | Bars | Eligible decisions |
| --- | --- | ---: | ---: |
| Training | 2020–2023 | 35,025 | 34,583 |
| Validation | 2024 | 8,784 | 8,783 |
| Test | 2025 | 8,760 | 8,759 |

The last open in each partition serves as its final wealth mark. An action never earns a return in the next partition. The normalization mean and population standard deviation are fitted on eligible training decisions only. Each normalized feature is clipped to ±10. The first validation and test states can use the immediately preceding completed hours.

The CSV is generated locally by the downloader. Binance Vision is the source of the market data and derived outputs, including results, charts, weights, and the empirical report. The [Binance Vision Dataset Terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md) specify attribution and [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for redistributed derivatives.

## Environment and learning

- **State.** The 28 values at open `i` include 24 lagged close-to-close log returns, 24-hour sample volatility, 24-hour log momentum, log-transformed prior volume (`log1p`), and the current position. Every market feature uses bars through `i−1`.
- **Action.** Choose cash (0) or fully long BTC (1) at open `i`. Hold to the next open. Positions reset to cash at episode start, and the end-of-partition open marks any remaining BTC without a forced sale.
- **Wealth and reward.** With action `a`, previous position `p`, one-way fee `c`, and open-to-open BTC return `r`, the wealth multiplier is `g = (1 − c·|a − p|)·(1 + a·r)`. The shaped reward is `100·[ln(g) − λ·min(0, g − 1)²]`. Test wealth uses the realized multiplier and fees, with no reward penalty in P&L.
- **DQN and Double DQN.** DQN maximizes over the target network's next-state Q-values. Double DQN selects the greedy next action with the online network and evaluates that action with the target network. Both use a 28→128→64→2 ReLU MLP. The reward ablation uses the same Double DQN setup with λ in {0, 5, 20}.
- **Training.** Adam at 0.0003, Huber loss, discount 0.99, replay capacity 50,000, minibatch 64, first update at step 256 and then every 4 steps. Target network syncs every 500 steps. Epsilon decreases from 1 to 0.05 over the first 70% of each run. Randomly sampled contiguous training episodes last up to 512 steps. Time-limited episodes within a valid run can bootstrap from the next state. The comparator uses a causal 24-hour momentum rule, long only when its lagged cumulative log return is positive.
- **Checkpoint selection.** Every 6,000 training steps, the greedy network runs on the 2024 split. Each run selects the checkpoint with highest summed validation reward for its own λ, breaking ties by selecting the earliest. All 12 weights are frozen before test evaluation.
- **Metrics.** Cumulative return is final wealth minus one. Sharpe and volatility use the sample standard deviation of hourly net simple returns and `sqrt(8760)` annualization. Sharpe uses a zero risk-free rate and is undefined for zero variance. Maximum drawdown includes the initial equity of 1. Turnover is `mean(|a − p|)`. The CSV also reports mean market exposure. Seed SD is the sample SD; 95% intervals use `mean ± t(0.975, n−1)·SD/sqrt(n)`. For a deterministic baseline or missing/constant-variance Sharpe, inapplicable uncertainty fields are blank.

## Deliverables

- **Models.** [All 12 weights](results/checkpoints/) · [Training scaler](results/normalization.npz). Individual download paths are listed below.
- **CSV evidence.** [Per-seed metrics](results/metrics.csv) · [Aggregates and intervals](results/summary.csv) · [Training/validation logs](results/learning.csv) · [Hourly test paths](results/curves.csv).
- **Figures.** [Price and split](results/figures/data.png) · [Training and validation](results/figures/learning.png) · [Equity](results/figures/equity.png) · [Drawdown](results/figures/drawdown.png) · [Strategy comparison](results/figures/comparison.png) · [Reward ablation](results/figures/ablation.png).
- **Frozen-policy supplement.** [Replay source](supplement.py) · [Per-policy fee scenarios](supplement/fee_runs.csv) · [Fee and exposure summaries](supplement/fee_summary.csv) · [Paired differences](supplement/paired_risk.csv) · [Validation checkpoints](supplement/validation_progress.csv) · [Supplement settings](supplement/metadata.json).
- **Supplement figures.** [Five fees by period](supplement/figures/fee_sensitivity.png) · [Exposure and switch rates](supplement/figures/risk_behavior.png) · [Validation returns by checkpoint](supplement/figures/validation_progress.png).
- **Tests.** [15 unit tests](logs/unit_tests.log) cover time alignment, fee and reward calculations, split boundaries, train-only normalization, gap handling, both target equations, and metrics. [Artifact verification](logs/reproduce_validation.log) recomputes all 15 policies from raw prices and saved weights, and checks checkpoint selection, accounting, per-seed statistics and confidence intervals. A [full retraining run](logs/reproduction_check.log) matched the delivered results exactly on the same CPU. [Data checks](logs/data_validation.log) and [paired-seed calculations](logs/formal_validation.log) record additional cross-checks.
- **Final acceptance.** [Independent replay and assignment checks](logs/final_acceptance_checks.log) · [Updated PPT validation](logs/report_final_validation.log).

| Checkpoint | Seed 42 | Seed 123 | Seed 2024 |
| --- | --- | --- | --- |
| DQN, λ=0 | [Download](results/checkpoints/DQN_seed42.pt) | [Download](results/checkpoints/DQN_seed123.pt) | [Download](results/checkpoints/DQN_seed2024.pt) |
| Double DQN, λ=0 | [Download](results/checkpoints/DDQN_seed42.pt) | [Download](results/checkpoints/DDQN_seed123.pt) | [Download](results/checkpoints/DDQN_seed2024.pt) |
| Double DQN, λ=5 | [Download](results/checkpoints/DDQN_risk_5_seed42.pt) | [Download](results/checkpoints/DDQN_risk_5_seed123.pt) | [Download](results/checkpoints/DDQN_risk_5_seed2024.pt) |
| Double DQN, λ=20 | [Download](results/checkpoints/DDQN_risk_20_seed42.pt) | [Download](results/checkpoints/DDQN_risk_20_seed123.pt) | [Download](results/checkpoints/DDQN_risk_20_seed2024.pt) |

To inspect a trained network, use `torch.load(path, map_location="cpu", weights_only=True)` and load its `state_dict` into `experiment.QNet()`. Use the included scaler and the feature ordering defined in `experiment.prepare`. The independent executable example is `verify_results.py`.

Edit the supplied PPTX directly in PowerPoint. To generate a separate report copy in the authoring environment, run `.venv/bin/python make_report.py --results results --data data/btcusdt_1h.csv --supplement supplement --output .scratch/rebuilt_final_project.pptx`. This optional step uses Node.js and the Codex presentation runtime. `ARTIFACT_TOOL_NODE`, `ARTIFACT_TOOL_MODULES`, and `PRESENTATIONS_SKILL_DIR` override their locations.

## Course submission

Fill in the student name, student ID, and GitHub link on the first slide before submitting. If the course project has multiple team members, include each name and ID and record their contributions in the report. The handout asks one team member to submit the PPT via Cyber Campus and publish the project with model links and a runnable README. The deadline provided for this project is December 9, 2026 at 24:00 KST. The handout permits AI coding assistance and requires students to personally review and verify assisted code.

## References

- Mnih et al. (2015). Human-level control through deep reinforcement learning. [Nature](https://doi.org/10.1038/nature14236).
- van Hasselt, Guez, and Silver (2016). Deep Reinforcement Learning with Double Q-learning. [AAAI preprint](https://arxiv.org/abs/1509.06461).
- Binance Vision. [Public market data and archive documentation](https://github.com/binance/binance-public-data).
