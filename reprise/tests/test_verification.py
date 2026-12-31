# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest
from collections.abc import Mapping

from reprise.measurement import Belief, Params, SettingParams
from reprise.verification import (
    imitation_weight,
    leader_settled,
    parent_shares,
    probe_kg,
)

SP = SettingParams(sigma_same=0.2, sigma_new=0.5, mu=0.0, tau=0.5)


def mean_margin_score(effects: Mapping[str, float]) -> float:
    return sum(effects.values()) / len(effects)


def belief(mean: float, sd: float, collapse: float = 0.02, honest: int = 1) -> Belief:
    return Belief(mean, sd, collapse, honest, runs=2, collapses=0, seeds=2)


class KnowledgeGradientTest(unittest.TestCase):
    def test_knowledge_gradient_is_largest_for_an_uncertain_near_tie(self) -> None:
        sure = {"a": belief(0.5, 0.05)}
        unsure = {"a": belief(0.5, 0.8)}
        kg_sure = probe_kg(sure, "a", SP, mean_margin_score, best_other=0.5)
        kg_unsure = probe_kg(unsure, "a", SP, mean_margin_score, best_other=0.5)
        far = probe_kg(unsure, "a", SP, mean_margin_score, best_other=5.0)
        self.assertGreater(kg_unsure, kg_sure)
        self.assertGreater(kg_unsure, far)


class ImitationTest(unittest.TestCase):
    def test_parent_shares_follow_the_geometric_pick_rule(self) -> None:
        shares = parent_shares(3, 0.5)
        self.assertAlmostEqual(sum(shares), 1.0)
        self.assertAlmostEqual(shares[0] / shares[1], 2.0)

    def test_the_top_entry_weighs_most(self) -> None:
        params = Params(settings={"a": SP}, h=0.5, descendants=2.0, p_top=0.5)
        weights = [imitation_weight(r, 3, params) for r in range(3)]
        self.assertAlmostEqual(sum(weights), 0.5 * 2.0)
        self.assertGreater(weights[0], weights[1])
        self.assertEqual(imitation_weight(None, 3, params), 0.0)


class SequentialStopTest(unittest.TestCase):
    def test_a_clearly_better_leader_settles_and_a_near_tie_does_not(self) -> None:
        params = Params(settings={"a": SP}, delta=0.1, alpha=0.1)
        leader = {"a": belief(2.0, 0.1)}
        far = {"a": belief(0.0, 0.1)}
        close = {"a": belief(1.9, 0.5)}
        self.assertTrue(leader_settled(leader, [far], params))
        self.assertFalse(leader_settled(leader, [close], params))
        self.assertTrue(leader_settled(leader, [], params))

    def test_an_unconfirmed_leader_is_never_settled(self) -> None:
        params = Params(settings={"a": SP}, delta=0.1, alpha=0.1)
        leader = {"a": belief(2.0, 0.1, honest=0)}
        self.assertFalse(leader_settled(leader, [], params))
