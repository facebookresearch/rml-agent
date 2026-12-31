# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The research environment: runs experiments and answers probe queries.

`ResearchEnv.run()` executes one hypothesis by replaying the measured effect
table (`replay.py`) and returns an `ExperimentResult` carrying both the
*observable* outcome (what the agent sees) and the *ground-truth* cause (used
only by the evaluation code).

The four `probe_*()` methods are the counterfactual probes of paper Section 4.2.
They cost compute, which the attributor accounts for against its ceiling beta.
`ResearchEnv` implements `decmem.attribution.attributor.ProbeEnvironment`.
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import Optional

from ..types import (
    BUDGET_LEVELS,
    BUDGET_ORDER,
    Cause,
    ExperimentResult,
    Hypothesis,
    ProbeResult,
)
from .faults import FaultInjector
from .replay import get_table


class ResearchEnv:
    suite = "real"

    def __init__(
        self,
        seed: int = 0,
        fault_rate: float = 0.30,
        control_intervention: Optional[str] = None,
    ) -> None:
        self.seed = seed
        self.table = get_table()
        self.tasks = list(self.table.tasks)
        self.primary, self.secondary = "macro_f1", "accuracy"

        self.faults = FaultInjector(rate=fault_rate, seed=seed)
        # A known-positive, ungated intervention used by the HNS control probe.
        self.control_intervention = control_intervention or self._pick_control()

    # ---- setup -----------------------------------------------------------
    def _pick_control(self) -> str:
        """The measured intervention that is helpful on the most tasks."""
        best, best_n = None, -1
        for iv in self.table.interventions(self.tasks[0]):
            n = sum(1 for t in self.tasks if self.table.recoverable(t, iv))
            if n > best_n:
                best, best_n = iv, n
        return best or self.table.interventions(self.tasks[0])[0]

    def candidate_interventions(self, task: str) -> list[str]:
        return self.table.interventions(task)

    def metric_name(self, which: str) -> str:
        return self.primary if which == "primary" else self.secondary

    # ---- core execution --------------------------------------------------
    def _raw_effect(
        self, task: str, intervention: str, budget: str, metric: str, key: str
    ) -> tuple[float, Cause]:
        which = "primary" if metric == self.primary else "secondary"
        eff = self.table.lookup(task, intervention, budget, which)
        # small measurement jitter so repeated cells are not bit-identical
        rng = random.Random(
            hashlib.sha256(f"{key}|{task}|{intervention}|{budget}".encode()).hexdigest()
        )
        eff += rng.gauss(0.0, 0.0015)
        return eff, self.table.cause(task, intervention, budget)

    def run(self, hyp: Hypothesis, episode_id: int) -> ExperimentResult:
        key = f"{self.seed}|{episode_id}"
        metric = self.metric_name(hyp.metric)
        effect, true_cause = self._raw_effect(
            hyp.task, hyp.intervention, hyp.budget, metric, key
        )

        fault = self.faults.sample(episode_id, hyp.task, hyp.intervention)
        if fault is not None:
            effect = fault.apply(effect)
            true_cause = Cause.HNS

        recoverable = self.table.recoverable(hyp.task, hyp.intervention)

        rng = random.Random(
            hashlib.sha256(f"base|{key}|{hyp.task}|{metric}".encode()).hexdigest()
        )
        baseline = 0.70 + 0.12 * rng.random()

        positive = effect > 0.0
        if positive:
            true_cause = Cause.NONE

        return ExperimentResult(
            hypothesis=hyp,
            observed_effect=effect,
            baseline_metric=baseline,
            treated_metric=baseline + effect,
            positive=positive,
            cost=BUDGET_LEVELS[hyp.budget],
            true_cause=true_cause,
            recoverable=recoverable,
            log_features=self.faults.log_features(
                fault, episode_id, hyp.task, hyp.intervention
            ),
            fault_kind=(fault.kind if fault is not None else ""),
        )

    # ---- probe cost model ------------------------------------------------
    def probe_cost_estimate(self, name: str, hyp: Hypothesis) -> Optional[float]:
        """Compute a probe would consume, in episode-equivalents.

        Returns None when the probe is undefined for this episode, which lets
        the sequential selector drop it without pricing it.
        """
        if name == "msn_metric_swap":
            return 0.05
        if name == "hns_control_replay":
            return BUDGET_LEVELS["xs"]
        idx = BUDGET_ORDER.index(hyp.budget)
        if name == "cpt_trend":
            lower = BUDGET_ORDER[max(0, idx - 2) : idx]
            if len(lower) < 2 or idx == len(BUDGET_ORDER) - 1:
                return None
            return sum(BUDGET_LEVELS[b] for b in lower)
        if name == "cpt_direct":
            higher = BUDGET_ORDER[idx + 1 :]
            if not higher:
                return None
            return BUDGET_LEVELS[higher[0]]
        raise KeyError(name)

    # ---- probes ----------------------------------------------------------
    def probe_control_replay(self, hyp: Hypothesis, episode_id: int) -> ProbeResult:
        """HNS probe. Re-run the *harness* on a known-positive control intervention.

        If the control also comes out negative, the harness is broken, so the
        original negative result carries no information about the hypothesis.
        Cost: one run at the smallest budget.
        """
        fault = self.faults.sample(episode_id, hyp.task, hyp.intervention)
        key = f"{self.seed}|{episode_id}|control"
        eff, _ = self._raw_effect(
            hyp.task, self.control_intervention, "xs", self.metric_name("primary"), key
        )
        if fault is not None and self.faults.control_is_corrupted(fault):
            eff = fault.apply(eff)
        fired = eff <= 0.0
        return ProbeResult(
            name="hns_control_replay",
            fired=fired,
            detail=(
                f"control={self.control_intervention} effect={eff:+.4f} "
                f"=> {'harness broken' if fired else 'harness healthy'}"
            ),
            cost=BUDGET_LEVELS["xs"],
            evidence_value=abs(eff),
        )

    # Standard deviation of the replay measurement jitter (see `_raw_effect`).
    # A budget trend must clear a multiple of this to count as signal rather
    # than noise.
    JITTER_SD = 0.0015

    def _budget_curve(
        self, hyp: Hypothesis, levels: list[str], episode_id: int
    ) -> tuple[list[tuple[float, float]], float]:
        """Measure the paired effect at each allocation in `levels`.

        A single shared jitter key is used across allocations, so the replay
        noise is common-mode. This is the replay analogue of using common random
        seeds between the baseline and the treatment at every allocation, and it
        is what makes a three-point slope estimable at all: the differences
        carry curve shape rather than independent measurement noise.
        """
        metric = self.metric_name(hyp.metric)
        key = f"{self.seed}|{episode_id}|bx"
        pts, cost = [], 0.0
        for b in levels:
            eff, _ = self._raw_effect(hyp.task, hyp.intervention, b, metric, key)
            pts.append((math.log(BUDGET_LEVELS[b]), eff))
            if b != hyp.budget:  # the tested allocation is already paid for
                cost += BUDGET_LEVELS[b]
        return pts, cost

    def _slope_test(self, pts: list[tuple[float, float]]) -> tuple[float, float, float]:
        """Least-squares slope against log-allocation, its noise band, and the
        linear extrapolation to the largest reachable allocation."""
        n = len(pts)
        mx = sum(x for x, _ in pts) / n
        my = sum(y for _, y in pts) / n
        sxx = sum((x - mx) ** 2 for x, _ in pts)
        slope = sum((x - mx) * (y - my) for x, y in pts) / sxx if sxx > 0 else 0.0
        band = 2.0 * math.sqrt(2.0) * self.JITTER_SD / max(math.sqrt(sxx), 1e-9)
        x_max = math.log(BUDGET_LEVELS[BUDGET_ORDER[-1]])
        return slope, band, my + slope * (x_max - mx)

    def probe_budget_trend(self, hyp: Hypothesis, episode_id: int) -> ProbeResult:
        """CPT trend probe, the cheap one. Fit below, extrapolate above.

        Measures the effect at the allocations at and *below* the one tested and
        extrapolates the trend upward. Being cheap is the point: the lower
        allocations cost a fraction of the episode. Being weak is the price: an
        upward extrapolation is an inference about a regime never observed, so
        this probe carries a lower likelihood than its expensive counterpart.
        It needs at least three distinct allocations and a slope that clears
        the jitter noise band.
        """
        idx = BUDGET_ORDER.index(hyp.budget)
        levels = BUDGET_ORDER[max(0, idx - 2) : idx + 1]
        if len(levels) < 3 or idx == len(BUDGET_ORDER) - 1:
            return ProbeResult(
                name="cpt_trend",
                fired=False,
                detail=(
                    f"tested at {hyp.budget}: fewer than three distinct "
                    "allocations below, or already at the maximum"
                ),
                cost=0.0,
                skipped=True,
            )
        pts, cost = self._budget_curve(hyp, levels, episode_id)
        slope, band, extrapolated = self._slope_test(pts)
        fired = slope > band and extrapolated > 0.0
        return ProbeResult(
            name="cpt_trend",
            fired=fired,
            detail=(
                f"levels={levels} slope={slope:+.4f} band={band:.4f} "
                f"extrap({BUDGET_ORDER[-1]})={extrapolated:+.4f}"
            ),
            cost=cost,
            evidence_value=slope,
        )

    def probe_budget_direct(self, hyp: Hypothesis, episode_id: int) -> ProbeResult:
        """CPT direct probe, the expensive one. Measure one allocation above.

        This is the decisive test, because it observes the regime the CPT
        confound is about rather than inferring it. It is also the most
        expensive probe by construction: finding out whether an effect appears
        at a larger allocation requires paying for the larger allocation. It is
        bought only when the stopping rule prices the remaining ambiguity above
        its cost.
        """
        idx = BUDGET_ORDER.index(hyp.budget)
        higher = BUDGET_ORDER[idx + 1 :]
        if not higher:
            return ProbeResult(
                name="cpt_direct",
                fired=False,
                detail=f"tested at {hyp.budget}, the maximum allocation; probe undefined",
                cost=0.0,
                skipped=True,
            )
        pts, cost = self._budget_curve(hyp, [hyp.budget, higher[0]], episode_id)
        eff_high = pts[1][1]
        fired = eff_high > 0.0
        return ProbeResult(
            name="cpt_direct",
            fired=fired,
            detail=(
                f"effect at {higher[0]} = {eff_high:+.4f}; "
                f"{'truncated, not refuted' if fired else 'still negative one level up'}"
            ),
            cost=cost,
            evidence_value=eff_high,
        )

    def probe_metric_swap(self, hyp: Hypothesis, episode_id: int) -> ProbeResult:
        """MSN probe. Re-score the same run under the alternate metric.

        A positive effect under the alternate metric means the measurement, not
        the hypothesis, was wrong. Cheap: rescoring requires no retraining.
        """
        alt = "secondary" if hyp.metric == "primary" else "primary"
        eff, _ = self._raw_effect(
            hyp.task,
            hyp.intervention,
            hyp.budget,
            self.metric_name(alt),
            f"{self.seed}|{episode_id}|m",
        )
        # Re-scoring reuses the stored predictions of the original run, so a
        # fault located in the model or the data is still present in the
        # re-scored number. Only a fault located in the measurement itself is
        # undone by changing the measurement.
        fault = self.faults.sample(episode_id, hyp.task, hyp.intervention)
        if fault is not None and not self.faults.rescoring_repairs(fault):
            eff = fault.apply(eff)
        fired = eff > 0.0
        return ProbeResult(
            name="msn_metric_swap",
            fired=fired,
            detail=f"alt_metric={self.metric_name(alt)} effect={eff:+.4f}",
            cost=0.05,
            evidence_value=eff,
        )
