# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest

from reprise.mlsbench_seam import LabelKeyedRow, LabelLookupBoard

ROW = {
    "model": "baseline:cutout",
    "seed": "mean",
    "test_acc_resnet56-cifar100": 75.2,
    "test_acc_mobilenetv2_fmnist": 94.5,
}


class LabelKeyedRowTest(unittest.TestCase):
    def test_a_hyphenated_label_finds_its_column(self) -> None:
        row = LabelKeyedRow(ROW)
        self.assertIn("resnet56-cifar100", row)
        self.assertEqual(row["resnet56-cifar100"], 75.2)

    def test_the_underscored_forms_still_match(self) -> None:
        self.assertEqual(LabelKeyedRow(ROW)["mobilenetv2-fmnist"], 94.5)

    def test_the_first_matching_column_wins(self) -> None:
        row = LabelKeyedRow({"val_acc_r20-c10": 1.0, "test_acc_r20_c10": 2.0})
        self.assertEqual(row["r20-c10"], 1.0)

    def test_an_unmatched_label_is_absent(self) -> None:
        row = LabelKeyedRow(ROW)
        self.assertNotIn("vgg16bn-cifar100", row)
        with self.assertRaises(KeyError):
            row["vgg16bn-cifar100"]

    def test_iteration_and_get_see_only_the_rows_own_columns(self) -> None:
        row = LabelKeyedRow(ROW)
        self.assertEqual(dict(row.items()), ROW)
        self.assertIsNone(row.get("resnet56-cifar100"))
        self.assertEqual(row["seed"], "mean")


class FakeBoard:
    path = "leaderboard.csv"

    def all_records(self) -> list[dict]:
        return [dict(ROW)]


class LabelLookupBoardTest(unittest.TestCase):
    def test_rows_answer_to_labels_and_the_rest_passes_through(self) -> None:
        board = LabelLookupBoard(FakeBoard())
        (row,) = board.all_records()
        self.assertEqual(row["resnet56-cifar100"], 75.2)
        self.assertEqual(board.path, "leaderboard.csv")
