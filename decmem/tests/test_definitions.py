# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Checks on the definitions the paper's claims rest on.

These run offline in a couple of seconds and are the first thing to run after
changing anything in `metrics.py`, `attribution/` or `store/`.
"""

import unittest

from decmem.attribution.posterior import combine, DEFAULT_LIKELIHOOD, DEFAULT_PRIOR
from decmem.memory.dec_mem import build_decmem
from decmem.metrics import attribution_scores, fnlr
from decmem.types import (
    Cause,
    Episode,
    ExperimentResult,
    Hypothesis,
    ProbeResult,
    RunRecord,
    Scope,
)


def _episode(
    ep_id: int,
    task: str,
    intervention: str,
    positive: bool,
    true_cause: Cause,
    attributed: Cause,
    recoverable: bool = True,
    effect: float = -0.01,
    posterior: dict[str, float] | None = None,
) -> Episode:
    hyp = Hypothesis(intervention=intervention, task=task)
    res = ExperimentResult(
        hypothesis=hyp,
        observed_effect=effect,
        baseline_metric=0.5,
        treated_metric=0.5 + effect,
        positive=positive,
        cost=1.0,
        true_cause=true_cause,
        recoverable=recoverable,
    )
    return Episode(
        episode_id=ep_id,
        hypothesis=hyp,
        result=res,
        attributed_cause=attributed,
        posterior=dict(posterior or {}),
    )


def _stream(episodes: list[Episode]) -> RunRecord:
    return RunRecord("decmem", "none", "real", 0, episodes)


def _rate(value: float | None) -> float:
    assert value is not None
    return value


class Definition1Test(unittest.TestCase):
    def test_fnlr_counts_a_pair_that_never_returns(self) -> None:
        """A confounded negative that is never re-proposed is locked in."""
        eps = [
            _episode(0, "t", "a", False, Cause.HNS, Cause.HNS),
            _episode(1, "t", "b", False, Cause.HNS, Cause.HNS),
            _episode(2, "t", "b", True, Cause.NONE, Cause.NONE, effect=0.02),
        ]
        # "a" never returns and is locked in; "b" is re-proposed and is not.
        self.assertAlmostEqual(_rate(fnlr(_stream(eps))), 0.5)

    def test_fnlr_ignores_a_negative_caused_by_the_hypothesis(self) -> None:
        """Only confounded negatives are at risk, so a HYP failure is not counted."""
        eps = [_episode(0, "t", "a", False, Cause.HYP, Cause.HYP, recoverable=False)]
        self.assertIsNone(fnlr(_stream(eps)))

    def test_fnlr_requires_the_negative_to_be_recoverable(self) -> None:
        eps = [_episode(0, "t", "a", False, Cause.HNS, Cause.HNS, recoverable=False)]
        self.assertIsNone(fnlr(_stream(eps)))

    def test_attribution_f1_averages_over_all_four_causes(self) -> None:
        """A cause that never occurs still enters the macro average with F1 0."""
        eps = [
            _episode(0, "t", "a", False, Cause.HNS, Cause.HNS),
            _episode(1, "t", "b", False, Cause.MSN, Cause.HNS),
        ]
        s = attribution_scores(_stream(eps))
        # HNS: precision 1/2, recall 1 -> F1 2/3; HYP, CPT, MSN -> 0.
        self.assertAlmostEqual(s["attr_macro_f1"], (2 / 3) / 4)
        self.assertAlmostEqual(s["attr_accuracy"], 0.5)
        self.assertEqual(s["n_negative"], 2)


class AttributionTest(unittest.TestCase):
    def test_a_skipped_probe_contributes_no_evidence(self) -> None:
        """Undefined is not the same as negative; a skipped probe must not update."""
        skipped = ProbeResult(name="cpt_direct", fired=False, detail="", skipped=True)
        probs = combine([skipped]).probs
        for c in Cause.negative_causes():
            self.assertAlmostEqual(probs[c], DEFAULT_PRIOR[c])

    def test_each_probe_points_at_its_own_cause(self) -> None:
        """A fired probe must make its family the most probable cause."""
        for name, cause in (
            ("hns_control_replay", Cause.HNS),
            ("cpt_direct", Cause.CPT),
            ("msn_metric_swap", Cause.MSN),
        ):
            post = combine([ProbeResult(name=name, fired=True, detail="")])
            self.assertEqual(post.argmax(), cause, name)

    def test_probe_likelihoods_cover_every_cause(self) -> None:
        for name, table in DEFAULT_LIKELIHOOD.items():
            missing = set(Cause.negative_causes()) - set(table)
            self.assertFalse(missing, f"{name} is missing {missing}")


class DecMemAllowsTest(unittest.TestCase):
    def test_decmem_keeps_a_hypothesis_whose_failure_was_not_its_fault(self) -> None:
        post = combine([ProbeResult(name="hns_control_replay", fired=True)])
        m = build_decmem()
        for ep_id in range(3):
            ep = _episode(
                ep_id,
                "t",
                "a",
                False,
                Cause.HNS,
                Cause.HNS,
                posterior=post.as_dict(),
            )
            self.assertEqual(m.write(ep), ["procedural_only:c0001"])
        self.assertTrue(m.allows("a", Scope(task="t")))
        self.assertAlmostEqual(m.store.claims["c0001"].kappa, 0.5)
