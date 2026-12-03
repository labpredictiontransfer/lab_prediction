from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from labpred.configuration import load_fixed_transfer_configs  # noqa: E402
from runs.build_seed_matrix import build_matrix  # noqa: E402


class ConfigurationContractTest(unittest.TestCase):
    def test_classification_has_four_frozen_sources(self) -> None:
        configs, identifier = load_fixed_transfer_configs(
            task_category="classification-abnorm",
            kidney_failure=True,
            target="BNP",
            frozen_classification_configs=(
                ROOT / "configs" / "frozen_transfer_configs_final.csv"
            ),
            frozen_regression_configs=(
                ROOT / "configs" / "regression_final_f3_matrix.csv"
            ),
        )
        self.assertEqual(len(configs), 4)
        self.assertEqual(identifier, "frozen_transfer_configs_final.csv")

    def test_regression_uses_fixed_outer_zero_configs(self) -> None:
        configs, identifier = load_fixed_transfer_configs(
            task_category="regression",
            kidney_failure=True,
            target="BNP",
            frozen_classification_configs=(
                ROOT / "configs" / "frozen_transfer_configs_final.csv"
            ),
            frozen_regression_configs=(
                ROOT / "configs" / "regression_final_f3_matrix.csv"
            ),
        )
        self.assertEqual(len(configs), 4)
        self.assertIn("outer_fold=0", identifier)

    def test_seed_builder_creates_grouped_unique_seeds(self) -> None:
        matrix, training_seeds = build_matrix(
            12,
            4,
            generator=random.Random(20261201),
        )
        self.assertEqual(matrix["training_seed"].nunique(), 12)
        self.assertEqual(matrix["data_seed_group"].nunique(), 3)
        self.assertEqual(matrix["split_seed"].nunique(), 3)
        self.assertEqual(matrix["source_sampling_seed"].nunique(), 3)
        self.assertEqual(len(set(training_seeds)), 12)
        self.assertTrue(
            matrix.groupby("data_seed_group")["split_seed"].nunique().eq(1).all()
        )
        self.assertTrue(
            matrix.groupby("data_seed_group")["source_sampling_seed"]
            .nunique()
            .eq(1)
            .all()
        )


if __name__ == "__main__":
    unittest.main()

