# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Cause attribution: map a negative episode to a posterior over its latent cause.

`ProbeAttributor` is DEC-MEM's attributor (paper Section 4.2). It starts from
the free execution-log prior and then buys counterfactual probes one at a
time, by expected risk reduction per unit cost, until no remaining probe pays
for itself. It follows DoVer's intervention-and-replay pattern (ICLR 2026),
applied to scientific rather than task failure.

The probes themselves are environment-specific. `ProbeEnvironment` states what
an environment must provide; `decmem.tasks.environment.ResearchEnv` is the
reference implementation used by the controlled evaluation.
"""

from __future__ import annotations

from typing import Optional, Protocol

from ..types import Cause, ExperimentResult, Hypothesis, ProbeResult
from .posterior import combine, DEFAULT_LIKELIHOOD, log_prior, Posterior


class ProbeEnvironment(Protocol):
    """What `ProbeAttributor` needs from the environment that ran the episode."""

    def probe_cost_estimate(self, name: str, hyp: Hypothesis) -> Optional[float]:
        """Compute the probe `name` would consume, in episode-equivalents, or
        None when the probe is undefined for this episode."""
        ...

    def probe_control_replay(self, hyp: Hypothesis, episode_id: int) -> ProbeResult:
        """HNS: re-run the harness on a known-positive control intervention."""
        ...

    def probe_budget_trend(self, hyp: Hypothesis, episode_id: int) -> ProbeResult:
        """CPT, cheap: fit the effect at and below the tested allocation."""
        ...

    def probe_budget_direct(self, hyp: Hypothesis, episode_id: int) -> ProbeResult:
        """CPT, decisive: measure the effect one allocation above."""
        ...

    def probe_metric_swap(self, hyp: Hypothesis, episode_id: int) -> ProbeResult:
        """MSN: re-score the same run under the alternate metric."""
        ...


class Attributor(Protocol):
    name: str

    def attribute(
        self, hyp: Hypothesis, res: ExperimentResult, episode_id: int
    ) -> tuple[Posterior, list[ProbeResult], float]:
        """Return (posterior, probes_run, probe_cost_in_episode_units)."""
        ...


ALL_PROBES = [
    "msn_metric_swap",
    "hns_control_replay",
    "cpt_trend",
    "cpt_direct",
]


# L[predicted][true]: the loss of applying write operation W_zhat when the true
# cause is z. Deliberately asymmetric, matching the argument in paper Section 4.2
# (values in the appendix, Eq. 6) that the two error directions are not equally
# costly.
#
#   predicting HYP when the truth is not HYP  -> the claim is refuted on an
#       experiment that never tested it. This is lock-in, and it is terminal
#       because the same memory gates the next proposal. Loss 1.0.
#   predicting not-HYP when the truth is HYP  -> a false claim survives a little
#       longer. Self-correcting on a later episode. Loss 0.3.
#   predicting the wrong non-HYP cause        -> the claim is exonerated either
#       way, so no lock-in; only the procedural record is misfiled. Loss 0.1.
def _loss(predicted: Cause, true: Cause) -> float:
    if predicted == true:
        return 0.0
    if predicted == Cause.HYP:
        return 1.0
    if true == Cause.HYP:
        return 0.3
    return 0.1


def bayes_risk(post: dict[Cause, float]) -> float:
    """R(P) = min over write operations of the expected loss of writing now."""
    return min(
        sum(p * _loss(zhat, z) for z, p in post.items())
        for zhat in Cause.negative_causes()
    )


class ProbeAttributor:
    """DEC-MEM's attributor: the cost-ordered evidence ladder.

    The first rung is the execution log, which is free and forms the prior.
    The remaining rungs are executed probes, selected greedily by expected risk
    reduction per unit cost (paper Eq. 1) and stopped as soon as no remaining
    probe pays for itself at price `gamma`. Spending therefore adapts to how
    conclusive the evidence in hand already is, and an expensive but decisive
    probe is bought whenever its value justifies its price. `beta` is only a
    safety ceiling on total probe compute per negative episode.
    """

    name = "probe"

    def __init__(
        self,
        env: ProbeEnvironment,
        beta: float = 3.0,
        gamma: float = 0.02,
    ):
        self.env = env
        self.beta = beta  # hard ceiling, in episode-equivalents
        self.gamma = gamma  # price of one episode-equivalent, in loss units

    def _run_one(self, name: str, hyp: Hypothesis, episode_id: int) -> ProbeResult:
        if name == "hns_control_replay":
            return self.env.probe_control_replay(hyp, episode_id)
        if name == "cpt_trend":
            return self.env.probe_budget_trend(hyp, episode_id)
        if name == "cpt_direct":
            return self.env.probe_budget_direct(hyp, episode_id)
        if name == "msn_metric_swap":
            return self.env.probe_metric_swap(hyp, episode_id)
        raise KeyError(name)

    def _expected_risk_after(self, post: dict[Cause, float], name: str) -> float:
        """E_u[R(P^u)] for probe `name`, marginalising over its two outcomes."""
        table = DEFAULT_LIKELIHOOD[name]
        total = 0.0
        for fired in (True, False):
            unnorm = {
                c: post[c] * (table[c] if fired else 1.0 - table[c]) for c in post
            }
            mass = sum(unnorm.values())
            if mass <= 0:
                continue
            total += mass * bayes_risk({c: v / mass for c, v in unnorm.items()})
        return total

    def attribute(
        self, hyp: Hypothesis, res: ExperimentResult, episode_id: int
    ) -> tuple[Posterior, list[ProbeResult], float]:
        # ---- the free log-derived prior -----------------------------------
        post = log_prior(res.log_features)

        ceiling = self.beta * max(res.cost, 1e-6)
        spent = 0.0
        run: list[ProbeResult] = []
        remaining = list(ALL_PROBES)

        # ---- executed probes: buy evidence while it pays for itself -------
        while remaining:
            r_now = bayes_risk(post)
            best, best_ratio = None, 0.0
            for name in remaining:
                cost = self.env.probe_cost_estimate(name, hyp)
                if cost is None:  # undefined for this episode
                    continue
                cost = max(cost, 1e-6)
                if spent + cost > ceiling:
                    continue
                gain = r_now - self._expected_risk_after(post, name)
                ratio = gain / cost
                if ratio > best_ratio:
                    best, best_ratio = name, ratio
            if best is None or best_ratio <= self.gamma:
                break
            pr = self._run_one(best, hyp, episode_id)
            remaining.remove(best)
            if pr.skipped:
                continue
            run.append(pr)
            spent += pr.cost
            post = combine([pr], prior=post).probs

        return Posterior(post), run, spent
