# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Cause-specific writing, the discard rule and the probe stopping rule."""

import unittest

from decmem.attribution.attributor import ALL_PROBES, ProbeAttributor
from decmem.attribution.posterior import log_prior
from decmem.store.claim_store import ClaimStore
from decmem.types import Cause, ExperimentResult, Hypothesis, ProbeResult, Scope


def _write(
    store: ClaimStore, cause: Cause, budget: str = "md", episode_id: int = 0
) -> list[str]:
    return store.apply_attributed_evidence(
        intervention="a",
        proposition="a improves primary on t",
        scope=Scope(task="t", budget=budget, metric="primary"),
        positive=False,
        effect=-0.01,
        posterior={cause: 1.0},
        reliability=0.9,
        episode_id=episode_id,
    )


class ClaimStoreTest(unittest.TestCase):
    def test_a_compute_negative_narrows_instead_of_refuting(self) -> None:
        store = ClaimStore()
        log = _write(store, Cause.CPT, budget="sm")
        self.assertEqual(log, ["scope_split:c0001->c0002:budget=sm"])
        parent, child = store.claims["c0001"], store.claims["c0002"]
        self.assertEqual(parent.kappa, 0.5)
        self.assertEqual(child.scope, Scope(task="t", budget="sm"))
        self.assertTrue(store.proposable("a", Scope(task="t")))

    def test_discard_needs_low_confidence_and_enough_refuting_scopes(self) -> None:
        store = ClaimStore()
        _write(store, Cause.HYP, budget="md", episode_id=0)
        _write(store, Cause.HYP, budget="md", episode_id=1)
        claim = store.claims["c0001"]
        self.assertLess(claim.kappa, store.cfg.theta)
        self.assertFalse(claim.retracted)  # one refuting scope only
        log = _write(store, Cause.HYP, budget="lg", episode_id=2)
        self.assertEqual(log, ["refute:c0001", "retract:c0001"])
        self.assertFalse(store.proposable("a", Scope(task="t")))


class _FakeEnv:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def probe_cost_estimate(self, name: str, hyp: Hypothesis | None) -> float:
        return {"msn_metric_swap": 0.05, "hns_control_replay": 0.25}.get(name, 1.0)

    def _probe(self, name: str) -> ProbeResult:
        self.calls.append(name)
        cost = self.probe_cost_estimate(name, None)
        return ProbeResult(name=name, fired=False, cost=cost)

    def probe_control_replay(self, hyp: Hypothesis, episode_id: int) -> ProbeResult:
        return self._probe("hns_control_replay")

    def probe_budget_trend(self, hyp: Hypothesis, episode_id: int) -> ProbeResult:
        return self._probe("cpt_trend")

    def probe_budget_direct(self, hyp: Hypothesis, episode_id: int) -> ProbeResult:
        return self._probe("cpt_direct")

    def probe_metric_swap(self, hyp: Hypothesis, episode_id: int) -> ProbeResult:
        return self._probe("msn_metric_swap")


def _result() -> tuple[Hypothesis, ExperimentResult]:
    hyp = Hypothesis(intervention="a", task="t", budget="md")
    res = ExperimentResult(
        hypothesis=hyp,
        observed_effect=-0.01,
        baseline_metric=0.7,
        treated_metric=0.69,
        positive=False,
        cost=1.0,
    )
    return hyp, res


class ProbeAttributorTest(unittest.TestCase):
    def test_no_probe_is_bought_when_evidence_is_too_expensive(self) -> None:
        env = _FakeEnv()
        hyp, res = _result()
        post, run, spent = ProbeAttributor(env, gamma=1e9).attribute(hyp, res, 0)
        self.assertEqual((run, spent, env.calls), ([], 0.0, []))
        self.assertEqual(post.probs, log_prior(res.log_features))

    def test_probes_are_bought_within_the_ceiling(self) -> None:
        env = _FakeEnv()
        hyp, res = _result()
        _, run, spent = ProbeAttributor(env, beta=3.0, gamma=0.02).attribute(
            hyp, res, 0
        )
        self.assertTrue(run)
        self.assertLessEqual(spent, 3.0 * res.cost)
        self.assertTrue(set(env.calls) <= set(ALL_PROBES))
        self.assertEqual(len(env.calls), len(set(env.calls)))
