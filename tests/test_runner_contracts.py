from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runs.run_seed_stability import _write_split_membership  # noqa: E402


class RunnerContractTest(unittest.TestCase):
    def test_split_membership_records_grouped_seed_design(self) -> None:
        train = pd.DataFrame({"patientunitstayid": [3, 1, 3]})
        test = pd.DataFrame({"patientunitstayid": [4, 2]})
        row = pd.Series(
            {
                "task_category": "classification-abnorm",
                "kidney_failure": True,
                "target": "BNP",
                "data_seed_group": 2,
                "training_seed_within_group": 3,
                "replicate_seed": 12345,
                "split_seed": 67890,
                "source_sampling_seed": 24680,
                "training_seed": 12345,
            }
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            path, digest = _write_split_membership(
                output_dir=Path(temporary_directory),
                job_index=0,
                row=row,
                train=train,
                test=test,
            )
            membership = pd.read_csv(path)
        self.assertEqual(len(digest), 64)
        self.assertEqual(membership["patientunitstayid"].tolist(), [1, 3, 2, 4])
        self.assertTrue(membership["split_seed"].eq(67890).all())
        self.assertTrue(membership["source_sampling_seed"].eq(24680).all())


if __name__ == "__main__":
    unittest.main()

