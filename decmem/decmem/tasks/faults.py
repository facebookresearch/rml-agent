# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Controlled harness-fault injection.

This is what gives ground-truth HNS labels, following the fault-injection
protocol used by AgenTracer and Aegis (both ICLR 2026) for failure attribution,
adapted here to *scientific* rather than task failure.

A fault corrupts the experimental harness, not the hypothesis. A faulted
harness also corrupts the HNS control replay -- which is exactly how that probe
detects it. Not every fault does (see `control_is_corrupted`), so the probe
can miss and attribution is not trivial.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Optional

FAULT_KINDS = [
    "label_shuffle",  # targets permuted -> effect collapses
    "zero_lr",  # optimiser never steps
    "wrong_split_eval",  # evaluated on the training split
    "feature_leak_removed",  # the informative column is dropped
    "metric_sign_flip",  # metric computed with inverted sign
    "seed_collision",  # treatment and control share a degenerate seed
]


# First rung of the evidence ladder. P(detector fires | fault kind), for the
# eight detectors in `attribution.posterior.LOG_LIKELIHOOD`. These encode which
# faults leave a mechanical trace in the execution log and which do not.
#
# `zero_lr`, `feature_leak_removed` and `wrong_split_eval` are LOUD: they
# reliably trip a detector, so the free log rung catches them. `label_shuffle`
# and `metric_sign_flip` are SILENT: a run that trains fine on permuted labels
# emits a clean log, so only an executed probe can catch them. `seed_collision`
# is the CONTROL-ADVERSARIAL case: the HNS control replay cannot see it by
# construction (see `control_is_corrupted`), but an artifact-hash comparison
# detects it for free, since the treatment and the baseline produce
# byte-identical outputs.
FAULT_LOG_SIGNATURE: dict[str, dict[str, float]] = {
    "label_shuffle": {"degenerate_pred": 0.20},
    "zero_lr": {"degenerate_pred": 0.85, "nonfinite_loss": 0.05},
    "wrong_split_eval": {"split_anomaly": 0.80},
    "feature_leak_removed": {"empty_feature": 0.65, "shape_mismatch": 0.10},
    "metric_sign_flip": {"degenerate_pred": 0.10, "split_anomaly": 0.10},
    "seed_collision": {"identical_hash": 0.95},
}

# False-positive rate of each detector on a healthy run. A clean log is weak
# evidence against the loud causes, so these must be small but non-zero.
CLEAN_LOG_FALSE_POSITIVE: dict[str, float] = {
    "oom_abort": 0.01,
    "timeout": 0.02,
    "nonfinite_loss": 0.01,
    "shape_mismatch": 0.005,
    "empty_feature": 0.01,
    "degenerate_pred": 0.04,
    "split_anomaly": 0.01,
    "identical_hash": 0.002,
}


@dataclass
class Fault:
    kind: str
    severity: float  # multiplicative damage in [0.5, 2.0]

    def apply(self, effect: float) -> float:
        """Corrupt an observed effect into a strong negative."""
        base = -abs(effect) - 0.02 * self.severity
        if self.kind == "metric_sign_flip":
            return -effect - 0.01 * self.severity
        if self.kind == "seed_collision":
            return -0.005 * self.severity
        return base


class FaultInjector:
    """Decides, deterministically per episode, whether the harness is broken."""

    def __init__(self, rate: float = 0.30, seed: int = 0) -> None:
        self.rate = rate
        self.seed = seed

    def _rng(self, key: str) -> random.Random:
        return random.Random(hashlib.sha256(f"{self.seed}|{key}".encode()).hexdigest())

    def sample(self, episode_id: int, task: str, intervention: str) -> Optional[Fault]:
        rng = self._rng(f"{episode_id}|{task}|{intervention}")
        if rng.random() >= self.rate:
            return None
        return Fault(kind=rng.choice(FAULT_KINDS), severity=rng.uniform(0.5, 2.0))

    def log_features(
        self, fault: Optional[Fault], episode_id: int, task: str, intervention: str
    ) -> dict[str, bool]:
        """The diagnostic vector a run's execution log would yield.

        Every detector is reported, firing or not, since a detector that did
        not fire is itself weak evidence. Draws are deterministic given the
        episode key so that a stream is reproducible.
        """
        rng = self._rng(f"log|{episode_id}|{task}|{intervention}")
        signature = FAULT_LOG_SIGNATURE.get(fault.kind, {}) if fault else {}
        feats: dict[str, bool] = {}
        for name, fp in CLEAN_LOG_FALSE_POSITIVE.items():
            p = signature.get(name, fp)
            feats[name] = rng.random() < p
        return feats

    @staticmethod
    def rescoring_repairs(fault: Optional[Fault]) -> bool:
        """Does re-scoring the same run under the alternative metric undo this fault?

        The MSN probe re-scores stored predictions; it does not retrain.
        Consequently a fault that corrupted the *model* is still present in the
        re-scored numbers, and only a fault located in the *measurement* is
        repaired by changing the measurement. Treating every re-score as clean
        would let the MSN probe exonerate broken runs as mismeasurements.
        """
        if fault is None:
            return True
        return fault.kind in ("wrong_split_eval", "metric_sign_flip")

    def control_is_corrupted(self, fault: Optional[Fault]) -> bool:
        """Does this fault also break the known-positive control of the HNS probe?

        `seed_collision` is deliberately *not* detectable by the control probe:
        it is a silent fault. This keeps the control probe's recall below 1.0,
        so the attribution problem is not trivially solvable.
        """
        if fault is None:
            return False
        return fault.kind != "seed_collision"
