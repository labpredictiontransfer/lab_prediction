from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from labpred.evaluation import summarize_seed_results  # noqa: E402


class EvaluationContractTest(unittest.TestCase):
    def test_summary_uses_sample_standard_deviation(self) -> None:
        n_seeds = 7
        frame = pd.DataFrame(
            {
                "task_category": ["regression"] * n_seeds,
                "kidney_failure": [True] * n_seeds,
                "target": ["BNP"] * n_seeds,
                "source": ["calcium"] * n_seeds,
                "model": ["transfer_rnn"] * n_seeds,
                "metric": ["MSE"] * n_seeds,
                "value": list(range(n_seeds)),
            }
        )
        summary = summarize_seed_results(
            frame,
            expected_n_seeds=n_seeds,
        )
        self.assertEqual(summary.loc[0, "n_seeds"], n_seeds)
        self.assertAlmostEqual(
            summary.loc[0, "mean_test_score"], (n_seeds - 1) / 2
        )
        self.assertAlmostEqual(
            summary.loc[0, "seed_SD"], frame["value"].std(ddof=1)
        )

    def test_incomplete_condition_is_rejected(self) -> None:
        n_seeds = 7
        observed = n_seeds - 1
        frame = pd.DataFrame(
            {
                "task_category": ["regression"] * observed,
                "kidney_failure": [True] * observed,
                "target": ["BNP"] * observed,
                "source": ["calcium"] * observed,
                "model": ["transfer_rnn"] * observed,
                "metric": ["MSE"] * observed,
                "value": list(range(observed)),
            }
        )
        with self.assertRaises(RuntimeError):
            summarize_seed_results(frame, expected_n_seeds=n_seeds)


if __name__ == "__main__":
    unittest.main()

