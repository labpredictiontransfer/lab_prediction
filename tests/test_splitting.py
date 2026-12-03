from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from labpred.splitting import (  # noqa: E402
    grouped_five_fold_splits,
    grouped_outer_split,
    repeated_holdout_split,
)


class GroupedSplittingTest(unittest.TestCase):
    def setUp(self) -> None:
        rows = []
        for stay_id in range(100):
            for lab_name in ("BNP", "calcium"):
                rows.append(
                    {
                        "patientunitstayid": stay_id,
                        "labname": lab_name,
                        "abnorm": (stay_id + (lab_name == "BNP")) % 2,
                    }
                )
        self.frame = pd.DataFrame(rows)

    def test_same_seed_reproduces_membership(self) -> None:
        first = repeated_holdout_split(
            self.frame, "classification-abnorm", split_seed=918273
        )
        second = repeated_holdout_split(
            self.frame, "classification-abnorm", split_seed=918273
        )
        self.assertEqual(
            set(first.test["patientunitstayid"]),
            set(second.test["patientunitstayid"]),
        )

    def test_train_and_test_stays_are_disjoint(self) -> None:
        split = repeated_holdout_split(
            self.frame, "classification-abnorm", split_seed=1515063035
        )
        self.assertFalse(
            set(split.train["patientunitstayid"])
            & set(split.test["patientunitstayid"])
        )
        self.assertGreater(split.n_test_stays, 0)

    def test_single_outer_fold_matches_five_fold_iterator(self) -> None:
        expected = list(
            grouped_five_fold_splits(
                self.frame, "classification-abnorm", split_seed=0
            )
        )[3]
        actual = grouped_outer_split(
            self.frame,
            "classification-abnorm",
            fold_index=3,
            split_seed=0,
        )
        self.assertEqual(
            set(actual.test["patientunitstayid"]),
            set(expected.test["patientunitstayid"]),
        )


if __name__ == "__main__":
    unittest.main()

