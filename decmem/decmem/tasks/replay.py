# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Replay environment backed by the MEASURED effect table.

Each cell of `data/effect_table.csv` was produced by two real model fits (one
without and one with the intervention). The episode loop reads those measured
deltas instead of retraining, which keeps the controlled evaluation cheap while
keeping every number traceable to a real run.

Ground truth for FNLR comes from the table itself: an intervention is
"genuinely helpful on this task" if its measured delta is positive at its best
reachable budget.

Confound structure
------------------
  HNS   injected, ground-truth labelled (protocol after AgenTracer/Aegis)
  CPT   natural -- present wherever the measured delta is negative at a low
        budget and positive at a higher one
  MSN   natural -- present wherever the sign differs between the primary and
        secondary metric
  HYP   the intervention is genuinely unhelpful everywhere

Natural CPT and MSN gating is comparatively rare in the measured data, so HNS
is the dominant confound in this suite.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast, Optional

import pandas as pd

from ..types import Cause

TABLE = Path(__file__).resolve().parents[2] / "data" / "effect_table.csv"


class MeasuredTable:
    """Lookup over the measured effect table, with derived ground truth."""

    def __init__(self, path: Path = TABLE) -> None:
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. The effect table ships with the repository "
                "as data/effect_table.csv; run from a source checkout."
            )
        df = pd.read_csv(path)
        df = df[df.get("error", "").fillna("") == ""] if "error" in df else df
        self.df = df
        self._cell: dict[tuple[str, str, str], tuple[float, float]] = {}
        for task, iv, budget, dp, ds in zip(
            df["task"],
            df["intervention"],
            df["budget"],
            df["delta_primary"],
            df["delta_secondary"],
        ):
            self._cell[(task, iv, budget)] = (float(dp), float(ds))

        self.tasks = sorted(df["task"].unique())
        self._ivs: dict[str, list[str]] = {
            t: sorted(df[df.task == t]["intervention"].unique()) for t in self.tasks
        }

        # ---- derived ground truth -------------------------------------
        self.best: dict[tuple[str, str], float] = {}
        self.true_cause_at: dict[tuple[str, str, str], Cause] = {}
        for key, g in df.groupby(["task", "intervention"]):
            t, iv = cast(tuple[str, str], key)
            best = float(g["delta_primary"].max())
            self.best[(t, iv)] = best
            for budget, dp_raw, ds_raw in zip(
                g["budget"], g["delta_primary"], g["delta_secondary"]
            ):
                dp, ds = float(dp_raw), float(ds_raw)
                if dp > 0:
                    c = Cause.NONE
                elif best > 0.002:
                    c = Cause.CPT  # helps elsewhere; starved here
                elif ds > 0.002:
                    c = Cause.MSN  # helps on the other metric
                else:
                    c = Cause.HYP  # genuinely unhelpful
                self.true_cause_at[(t, iv, budget)] = c

    def interventions(self, task: str) -> list[str]:
        return self._ivs[task]

    def lookup(self, task: str, iv: str, budget: str, metric: str) -> float:
        dp, ds = self._cell.get((task, iv, budget), (-0.01, -0.01))
        return dp if metric == "primary" else ds

    def cause(self, task: str, iv: str, budget: str) -> Cause:
        return self.true_cause_at.get((task, iv, budget), Cause.HYP)

    def recoverable(self, task: str, iv: str) -> bool:
        return self.best.get((task, iv), -1.0) > 0.002

    def summary(self) -> dict:
        n_pairs = len(self.best)
        n_true = sum(1 for v in self.best.values() if v > 0.002)
        causes = pd.Series(
            [c.value for c in self.true_cause_at.values()]
        ).value_counts()
        return {
            "tasks": len(self.tasks),
            "pairs": n_pairs,
            "helpful_pairs": n_true,
            "cells": len(self._cell),
            "cause_mix": causes.to_dict(),
        }


_TABLE: Optional[MeasuredTable] = None


def get_table() -> MeasuredTable:
    global _TABLE
    if _TABLE is None:
        _TABLE = MeasuredTable()
    return _TABLE
