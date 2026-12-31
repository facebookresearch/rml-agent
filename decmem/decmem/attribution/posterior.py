# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Noisy-channel Bayesian combination of probe outcomes into P(z | tau, probes).

Each probe is modelled as a conditionally-independent noisy detector of one
cause. The likelihood table encodes each probe's true-positive and
false-positive rate; these are fixed calibration constants (paper Section 4.2)
and are never re-estimated during a run.

The output posterior matters more than the argmax: the write router uses the
full distribution, and `Claim.bayes_update` weights the confidence update by the
posterior's max mass. A probe set that is uncertain therefore barely moves any
claim's confidence -- which is the mechanism that prevents lock-in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ..types import Cause, ProbeResult

# P(probe fires | cause). Rows: probe name. Columns: cause.
DEFAULT_LIKELIHOOD: dict[str, dict[Cause, float]] = {
    "hns_control_replay": {
        Cause.HNS: 0.85,
        Cause.HYP: 0.05,
        Cause.CPT: 0.06,
        Cause.MSN: 0.05,
    },
    # The cheap trend probe extrapolates into a regime it never observed, so it
    # is a weaker detector than the direct measurement and is priced as such.
    "cpt_trend": {Cause.HNS: 0.15, Cause.HYP: 0.14, Cause.CPT: 0.55, Cause.MSN: 0.15},
    "cpt_direct": {Cause.HNS: 0.08, Cause.HYP: 0.05, Cause.CPT: 0.90, Cause.MSN: 0.08},
    "msn_metric_swap": {
        Cause.HNS: 0.06,
        Cause.HYP: 0.07,
        Cause.CPT: 0.10,
        Cause.MSN: 0.85,
    },
}

DEFAULT_PRIOR: dict[Cause, float] = {
    Cause.HYP: 0.40,
    Cause.HNS: 0.30,
    Cause.CPT: 0.20,
    Cause.MSN: 0.10,
}

# First rung of the evidence ladder: P(log feature fires | cause).
#
# These are fixed a priori from what each pattern can mechanically indicate,
# never fitted. No feature separates HYP from MSN by much, because a log reports
# that a run crashed or degenerated, not that a healthy run tested the wrong
# thing. That is why the executed probes remain necessary rather than being
# replaced by the log.
LOG_LIKELIHOOD: dict[str, dict[Cause, float]] = {
    "oom_abort": {Cause.HYP: 0.02, Cause.HNS: 0.35, Cause.CPT: 0.55, Cause.MSN: 0.02},
    "timeout": {Cause.HYP: 0.03, Cause.HNS: 0.20, Cause.CPT: 0.60, Cause.MSN: 0.03},
    "nonfinite_loss": {
        Cause.HYP: 0.02,
        Cause.HNS: 0.70,
        Cause.CPT: 0.05,
        Cause.MSN: 0.02,
    },
    "shape_mismatch": {
        Cause.HYP: 0.01,
        Cause.HNS: 0.75,
        Cause.CPT: 0.02,
        Cause.MSN: 0.02,
    },
    "empty_feature": {
        Cause.HYP: 0.02,
        Cause.HNS: 0.65,
        Cause.CPT: 0.03,
        Cause.MSN: 0.03,
    },
    "degenerate_pred": {
        Cause.HYP: 0.08,
        Cause.HNS: 0.45,
        Cause.CPT: 0.20,
        Cause.MSN: 0.30,
    },
    "split_anomaly": {
        Cause.HYP: 0.02,
        Cause.HNS: 0.10,
        Cause.CPT: 0.03,
        Cause.MSN: 0.70,
    },
    "identical_hash": {
        Cause.HYP: 0.01,
        Cause.HNS: 0.90,
        Cause.CPT: 0.01,
        Cause.MSN: 0.01,
    },
}


def log_prior(
    features: dict[str, bool] | None,
    base: dict[Cause, float] | None = None,
) -> dict[Cause, float]:
    """Fold the free log-derived diagnostics into a prior over causes.

    `features` maps a detector name from `LOG_LIKELIHOOD` to whether it fired.

    Only *firing* detectors contribute. The detectors are far from
    conditionally independent, since the overwhelming majority of runs trip
    none of them, so multiplying in the complement of every silent detector
    would compound eight nearly-redundant likelihood ratios and drive the prior
    sharply towards HYP. An over-confident prior on HYP suppresses probing,
    because the stopping rule sees an apparently settled posterior and declines
    to buy evidence.

    A log reports that a run crashed or degenerated. A clean log does not
    report that a healthy run tested the right thing, so it leaves the prior
    where it was.
    """
    prior = dict(base or DEFAULT_PRIOR)
    if not features:
        return prior
    fired_any = False
    for name, fired in features.items():
        if not fired:
            continue
        table = LOG_LIKELIHOOD.get(name)
        if table is None:
            continue
        fired_any = True
        for c in prior:
            prior[c] *= table.get(c, 0.1)
    if not fired_any:
        return dict(base or DEFAULT_PRIOR)
    z = sum(prior.values())
    if z <= 0:
        return {c: 1.0 / len(prior) for c in prior}
    return {c: v / z for c, v in prior.items()}


@dataclass
class Posterior:
    probs: dict[Cause, float]

    def argmax(self) -> Cause:
        return max(self.probs.items(), key=lambda kv: kv[1])[0]

    def confidence(self) -> float:
        return max(self.probs.values())

    def reliability(self) -> float:
        """Map posterior sharpness into the [0.5, 0.95] band used by Bayes updates.

        A flat posterior (0.25 each) gives 0.5 -- an uninformative update.
        A sharp posterior (1.0) gives 0.95 -- a decisive one.
        """
        c = self.confidence()
        return float(min(0.95, max(0.5, 0.5 + (c - 0.25) * (0.45 / 0.75))))

    def as_dict(self) -> dict[str, float]:
        return {k.value: round(v, 5) for k, v in self.probs.items()}


def combine(
    probes: Iterable[ProbeResult],
    prior: dict[Cause, float] | None = None,
    likelihood: dict[str, dict[Cause, float]] | None = None,
) -> Posterior:
    prior = prior or DEFAULT_PRIOR
    likelihood = likelihood or DEFAULT_LIKELIHOOD

    post = {c: float(prior.get(c, 0.25)) for c in Cause.negative_causes()}
    for pr in probes:
        # A skipped probe is undefined for this episode, not a negative
        # observation, so it must contribute no likelihood term at all.
        if getattr(pr, "skipped", False):
            continue
        table = likelihood.get(pr.name)
        if table is None:
            continue
        for c in post:
            p_fire = table.get(c, 0.1)
            post[c] *= p_fire if pr.fired else (1.0 - p_fire)

    z = sum(post.values())
    if z <= 0:
        post = {c: 1.0 / len(post) for c in post}
    else:
        post = {c: v / z for c, v in post.items()}
    return Posterior(post)
