"""Unit tests on small fixtures for accounting, timing, and data hygiene."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiment import QNet, TradingEnv, bootstrap_values, ci, decision_runs, evaluate, load_data, metrics, prepare


def hourly_fixture(n=2000, start="2020-01-01"):
    """Build deterministic, non-market input for unit tests only."""
    rng = np.random.default_rng(216)
    prices = 100 * np.exp(rng.normal(0, 0.012, n).cumsum())
    return pd.DataFrame(
        {
            "timestamp": pd.date_range(start, periods=n, freq="h", tz="UTC"),
            "open": prices,
            "close": prices * np.exp(rng.normal(0, 0.001, n)),
            "volume": rng.lognormal(4, 0.5, n),
        }
    )


class TradingEnvironmentTests(unittest.TestCase):
    def setUp(self):
        features = np.zeros((4, 27), dtype=np.float32)
        features[1, 0] = 1
        self.env = TradingEnv(features, np.array([100.0, 110.0, 99.0, 99.0]), fee=0.001, risk=5.0)

    def test_position_state_and_execution(self):
        state = self.env.reset(0, 3)
        self.assertEqual(state.shape, (28,))
        self.assertEqual(state[-1], 0)
        state, reward, done, info = self.env.step(1)
        self.assertFalse(done)
        self.assertEqual(state[0], 1)
        self.assertEqual(state[-1], 1)
        self.assertEqual(info["turnover"], 1)
        self.assertAlmostEqual(info["net"], 0.999 * 1.10 - 1)
        self.assertAlmostEqual(info["equity"], 0.999 * 1.10)
        self.assertAlmostEqual(reward, 100 * np.log(0.999 * 1.10))

    def test_downside_penalty_and_fee_only_on_switch(self):
        self.env.reset(0, 3)
        self.env.step(1)
        _, reward, _, info = self.env.step(1)
        self.assertEqual(info["turnover"], 0)
        self.assertAlmostEqual(reward, 100 * (np.log(0.90) - 5 * 0.10**2))
        state, reward, done, info = self.env.step(0)
        self.assertTrue(done)
        self.assertEqual(state[-1], 0)
        self.assertEqual(info["turnover"], 1)
        self.assertAlmostEqual(reward, 100 * (np.log(0.999) - 5 * 0.001**2))
        self.assertAlmostEqual(info["equity"], 0.999 * 1.10 * 0.90 * 0.999)
        with self.assertRaises(ValueError):
            self.env.step(0)

    def test_cash_reward_and_episode_reset(self):
        self.env.reset(0, 3)
        self.env.step(1)
        state = self.env.reset(1, 3)
        self.assertEqual(state[-1], 0)
        with self.assertRaises(ValueError):
            self.env.step(2)
        _, reward, _, info = self.env.step(0)
        self.assertEqual(reward, 0)
        self.assertEqual(info["equity"], 1)
        self.assertEqual(info["turnover"], 0)

    def test_batched_policy_matches_sequential_greedy_execution(self):
        features = np.random.default_rng(4).normal(size=(50, 27)).astype(np.float32)
        prices = np.linspace(100, 110, len(features))
        torch.manual_seed(4)
        net = QNet().eval()
        env = TradingEnv(features, prices)
        batched = evaluate(net, env, (0, 49), np.zeros(50), torch.device("cpu"))
        state = env.reset(0, 49)
        positions = []
        with torch.inference_mode():
            for _ in range(49):
                action = int(net(torch.from_numpy(state).unsqueeze(0)).argmax())
                state, _, _, info = env.step(action)
                positions.append(info["position"])
        np.testing.assert_array_equal(batched["position"], positions)


class PreprocessingTests(unittest.TestCase):
    def test_exact_feature_alignment(self):
        df = hourly_fixture()
        x, momentum, _, mu, sd = prepare(df)
        i = 1500
        prior = np.diff(np.log(df["close"].to_numpy()[i - 25:i]))
        expected = np.r_[prior[::-1], prior.std(ddof=1), prior.sum(), np.log1p(df["volume"].iloc[i - 1])]
        np.testing.assert_allclose(x[i], np.clip((expected - mu) / sd, -10, 10), atol=1e-6)
        self.assertAlmostEqual(momentum[i], prior.sum())

    def test_mutating_current_and_future_bars_cannot_change_current_state(self):
        df = hourly_fixture()
        x, _, _, mu, sd = prepare(df)
        i = 1820
        df.loc[i:, "close"] *= 1.20
        df.loc[i:, "volume"] *= 10
        y, _, _, altered_mu, altered_sd = prepare(df)
        np.testing.assert_array_equal(x[i - 1:i + 1], y[i - 1:i + 1])
        np.testing.assert_array_equal(mu, altered_mu)
        np.testing.assert_array_equal(sd, altered_sd)
        self.assertFalse(np.array_equal(x[i + 1], y[i + 1]))

    def test_scaler_excludes_validation_and_test(self):
        df = hourly_fixture()
        x, _, bounds, mu, sd = prepare(df)
        first_val, _ = bounds["val"]
        df.loc[first_val:, "close"] *= 100
        df.loc[first_val:, "volume"] *= 50
        altered, _, _, altered_mu, altered_sd = prepare(df)
        np.testing.assert_array_equal(mu, altered_mu)
        np.testing.assert_array_equal(sd, altered_sd)
        np.testing.assert_array_equal(x[25:first_val], altered[25:first_val])

    def test_split_does_not_use_next_partition_open(self):
        df = hourly_fixture()
        x, momentum, bounds, _, _ = prepare(df)
        for current, following in (("train", "val"), ("val", "test")):
            first, last_mark = bounds[current]
            self.assertEqual(last_mark + 1, bounds[following][0])
            env = TradingEnv(x, df["open"].to_numpy())
            curve = evaluate(None, env, bounds[current], momentum, torch.device("cpu"), "Buy & Hold")
            self.assertEqual(len(curve), last_mark - first)
            self.assertEqual(curve["index"].iloc[-1], last_mark)
            expected_equity = 0.999 * df["open"].iloc[last_mark] / df["open"].iloc[first]
            self.assertAlmostEqual(curve["equity"].iloc[-1], expected_equity)

    def test_reader_handles_epoch_units_and_rejects_invalid_rows(self):
        df = hourly_fixture(30)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hourly.csv"
            for unit, factor in (("s", 1), ("ms", 1_000), ("us", 1_000_000)):
                with self.subTest(unit=unit):
                    epoch = df.assign(timestamp=df["timestamp"].dt.as_unit("s").astype("int64") * factor)
                    epoch.to_csv(path, index=False)
                    np.testing.assert_array_equal(load_data(path)["timestamp"], df["timestamp"])
            duplicate = pd.concat([df, df.iloc[[1]]], ignore_index=True)
            duplicate.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_data(path)
            df.assign(volume=np.nan).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_data(path)

    def test_gap_ends_training_run_and_requires_fresh_history(self):
        df = hourly_fixture().drop(500).reset_index(drop=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gapped.csv"
            df.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_data(path)
            x, _, bounds, _, _ = prepare(load_data(path, allow_gaps=True))

        self.assertFalse(np.isfinite(x[500:525]).any())
        self.assertTrue(np.isfinite(x[525]).all())
        self.assertEqual(decision_runs(x, bounds["train"]), [(25, 499), (525, bounds["train"][1])])

    def test_validation_and_test_refuse_gaps(self):
        for index, split in ((1500, "val"), (1850, "test")):
            with self.subTest(split=split):
                with self.assertRaisesRegex(ValueError, split):
                    prepare(hourly_fixture().drop(index).reset_index(drop=True))


class MetricTests(unittest.TestCase):
    def test_wealth_drawdown_and_annualization(self):
        hourly = np.array([-0.05, 0.10, -0.20])
        rows = pd.DataFrame(
            {"net": hourly, "equity": np.cumprod(1 + hourly), "turnover": [1, 0, 1], "position": [1, 1, 0]}
        )
        report = metrics(rows)
        self.assertAlmostEqual(report["return"], 0.95 * 1.10 * 0.80 - 1)
        self.assertAlmostEqual(report["mdd"], 0.20)
        self.assertAlmostEqual(report["turnover"], 2 / 3)
        self.assertAlmostEqual(report["volatility"], hourly.std(ddof=1) * np.sqrt(8760))
        self.assertAlmostEqual(report["sharpe"], hourly.mean() / hourly.std(ddof=1) * np.sqrt(8760))

    def test_zero_variance_cash_has_undefined_sharpe(self):
        rows = pd.DataFrame({"net": [0, 0, 0], "equity": [1, 1, 1], "turnover": [0, 0, 0], "position": [0, 0, 0]})
        report = metrics(rows)
        self.assertTrue(np.isnan(report["sharpe"]))
        self.assertEqual(report["return"], 0)
        self.assertEqual(report["volatility"], 0)

    def test_three_seed_ci_uses_sample_sd_and_student_t(self):
        mean, sd, half, n = ci(pd.Series([1.0, 2.0, 3.0]))
        self.assertEqual((mean, sd, n), (2.0, 1.0, 3))
        self.assertAlmostEqual(half, 4.30265273 / np.sqrt(3))
        _, sd, half, n = ci(pd.Series([1.0, np.nan]))
        self.assertEqual(n, 1)
        self.assertTrue(np.isnan(sd))
        self.assertTrue(np.isnan(half))


class BellmanTargetTests(unittest.TestCase):
    def test_ddqn_selects_online_and_evaluates_with_target(self):
        states = torch.zeros((2, 28))
        online = lambda _: torch.tensor([[4.0, 1.0], [1.0, 4.0]])
        target = lambda _: torch.tensor([[2.0, 8.0], [9.0, 3.0]])
        torch.testing.assert_close(bootstrap_values(online, target, states, "dqn"), torch.tensor([8.0, 9.0]))
        torch.testing.assert_close(bootstrap_values(online, target, states, "ddqn"), torch.tensor([2.0, 3.0]))


if __name__ == "__main__":
    unittest.main()
