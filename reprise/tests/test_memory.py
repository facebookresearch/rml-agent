# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest
from collections.abc import Mapping

from reprise.measurement import (
    Belief,
    Measurement,
    Params,
    SEED42,
    setting_belief,
    SettingParams,
)
from reprise.memory import (
    DEMOTE,
    display_entry,
    display_text,
    HOLD,
    PROMOTE,
    refine_quota_problem,
    verdict,
)

SP = SettingParams(sigma_same=0.2, sigma_new=0.5, mu=0.0, tau=0.5)


def mean_margin_score(effects: Mapping[str, float]) -> float:
    return sum(effects.values()) / len(effects)


def belief(mean: float, sd: float, collapse: float = 0.02, honest: int = 1) -> Belief:
    return Belief(mean, sd, collapse, honest, runs=2, collapses=0, seeds=2)


class VerdictTest(unittest.TestCase):
    def setUp(self) -> None:
        self.params = Params(settings={"a": SP, "b": SP}, delta=0.1)

    def test_a_likely_collapse_demotes_with_its_cause(self) -> None:
        b = Belief(1.0, 0.2, 0.4, honest=1, runs=3, collapses=1, seeds=2)
        v = verdict({"a": b, "b": belief(1.0, 0.2)}, self.params)
        self.assertEqual(v.tier, DEMOTE)
        self.assertIn("collapsed on a in 1 of 3 runs", v.cause)

    def test_promotion_needs_an_honest_run_on_every_setting(self) -> None:
        good = {"a": belief(1.0, 0.2), "b": belief(1.0, 0.2)}
        self.assertEqual(verdict(good, self.params).tier, PROMOTE)
        unconfirmed = {**good, "b": belief(1.0, 0.2, honest=0)}
        self.assertEqual(verdict(unconfirmed, self.params).tier, HOLD)

    def test_discard_needs_clean_runs_at_distinct_seeds(self) -> None:
        bad = Belief(-1.0, 0.2, 0.02, honest=1, runs=2, collapses=0, seeds=1)
        self.assertEqual(verdict({"a": bad, "b": bad}, self.params).tier, HOLD)
        twice = Belief(-1.0, 0.2, 0.02, honest=2, runs=2, collapses=0, seeds=2)
        self.assertEqual(verdict({"a": twice, "b": twice}, self.params).tier, DEMOTE)


class DisplayTest(unittest.TestCase):
    def test_the_entry_shows_the_optimistic_index_and_fresh_seed_count(self) -> None:
        params = Params(settings={"a": SP}, z=2.0)
        ms = [Measurement("a", 42, 51.0, SEED42)]
        beliefs = {"a": setting_belief(ms, 50.0, params.for_setting("a"))}
        entry = display_entry(beliefs, {"a": 50.0}, params, mean_margin_score)
        self.assertGreater(entry["optimistic"], entry["posterior"])
        text = display_text(entry, params.z)
        self.assertIn("optimistic estimate of score", text)
        self.assertIn("measured at 0 fresh seed(s), 1 run(s) in all", text)
        self.assertIn("not yet confirmed", text)
        self.assertNotIn("51.00", text)


class RefineQuotaTest(unittest.TestCase):
    def test_a_proposal_must_build_on_the_listed_candidates(self) -> None:
        def h(action: str, parents: list[str]) -> dict:
            return {"title": "t", "action": action, "parents": parents}

        listed = {"idea_3", "idea_7"}
        self.assertEqual(refine_quota_problem({}, listed, 0), "")
        short = {"hypotheses": [h("refine", ["idea_3"]), h("propose", [])]}
        self.assertIn("1 do", refine_quota_problem(short, listed, 2))
        enough = {
            "hypotheses": [h("refine", ["idea_3"]), h("combine", ["idea_7", "idea_9"])]
        }
        self.assertEqual(refine_quota_problem(enough, listed, 2), "")
        elsewhere = {"hypotheses": [h("refine", ["idea_9"])]}
        self.assertTrue(refine_quota_problem(elsewhere, listed, 1))
