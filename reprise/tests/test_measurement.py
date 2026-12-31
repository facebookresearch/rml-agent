# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import json
import math
import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from reprise.measurement import (
    Belief,
    calibrate,
    Calibration,
    calibration_pairs,
    combine,
    data_only,
    DEAD_EFFECT,
    expected_score,
    family_prior,
    hand_params,
    held_out_prior,
    HONEST,
    load_evidence,
    Measurement,
    online_params,
    online_setting,
    Params,
    params_from_json,
    params_to_json,
    SEED42,
    setting_belief,
    setting_scores,
    SettingParams,
)
from reprise.mlsbench_seam import ScoreSpecBundle

SP = SettingParams(sigma_same=0.2, sigma_new=0.5, mu=0.0, tau=0.5)


def mean_margin_score(effects: Mapping[str, float]) -> float:
    return sum(effects.values()) / len(effects)


def belief(mean: float, sd: float, collapse: float = 0.02, honest: int = 1) -> Belief:
    return Belief(mean, sd, collapse, honest, runs=2, collapses=0, seeds=2)


class SettingBeliefTest(unittest.TestCase):
    def test_a_search_seed_run_is_corrected_by_its_offset(self) -> None:
        biased = SettingParams(**{**SP.__dict__, "seed42_bias": 0.8})
        honest = setting_belief([Measurement("a", 5000, 51.0, HONEST)], 50.0, biased)
        searched = setting_belief([Measurement("a", 42, 51.0, SEED42)], 50.0, biased)
        self.assertAlmostEqual(searched.mean, honest.mean - 0.8 * 0.5, places=6)
        self.assertEqual(searched.honest, 0)
        self.assertEqual(honest.honest, 1)

    def test_same_seed_reruns_share_one_seed_draw(self) -> None:
        once = setting_belief([Measurement("a", 5000, 51.0)], 50.0, SP)
        rerun = setting_belief(
            [Measurement("a", 5000, 51.0), Measurement("a", 5000, 51.0)], 50.0, SP
        )
        spread = setting_belief(
            [Measurement("a", 5000, 51.0), Measurement("a", 5001, 51.0)], 50.0, SP
        )
        self.assertLess(spread.sd, rerun.sd)
        self.assertLess(rerun.sd, once.sd)
        self.assertEqual((rerun.seeds, rerun.honest), (1, 1))
        self.assertEqual((spread.seeds, spread.honest), (2, 2))

    def test_a_collapse_raises_the_programs_rate_but_not_its_mean(self) -> None:
        clean = [Measurement("a", 5000, 51.0)]
        with_collapse = clean + [Measurement("a", 5001, 1.0)]
        b0 = setting_belief(clean, 50.0, SP)
        b1 = setting_belief(with_collapse, 50.0, SP)
        self.assertAlmostEqual(b0.mean, b1.mean)
        self.assertGreater(b1.collapse, 3 * b0.collapse)
        self.assertEqual((b1.collapses, b1.runs), (1, 2))

    def test_a_prior_override_replaces_the_population(self) -> None:
        b = setting_belief([], 50.0, SP, prior=(1.5, 0.3))
        self.assertAlmostEqual(b.mean, 1.5)
        self.assertAlmostEqual(b.sd, 0.3)


class ScoreTest(unittest.TestCase):
    def test_collapse_risk_lowers_the_expected_score(self) -> None:
        safe = {"a": belief(1.0, 0.2, 0.0), "b": belief(1.0, 0.2, 0.0)}
        risky = {**safe, "b": belief(1.0, 0.2, 0.25)}
        self.assertAlmostEqual(expected_score(safe, mean_margin_score), 1.0)
        expected = 0.75 * 1.0 + 0.25 * (1.0 + DEAD_EFFECT) / 2
        self.assertAlmostEqual(expected_score(risky, mean_margin_score), expected)
        self.assertAlmostEqual(expected_score(safe, mean_margin_score, z=2.0), 1.4)


class FakeSpec:
    def __init__(self, settings: list[str]) -> None:
        self.settings = {name: object() for name in settings}


def mean_accuracy(spec: FakeSpec, record: dict, anchors: Any) -> float:
    return sum(record[f"acc_{name}"] for name in spec.settings) / len(spec.settings)


SCORING = ScoreSpecBundle(
    spec=FakeSpec(["a", "b", "c"]), anchors=None, score_record=mean_accuracy
)


class SettingScoresTest(unittest.TestCase):
    def test_each_setting_is_scored_on_its_own(self) -> None:
        scores = setting_scores(SCORING, {"acc_a": 0.2, "acc_b": 0.4, "acc_c": 0.9})
        self.assertEqual(scores, {"a": 0.2, "b": 0.4, "c": 0.9})
        # The bundle's spec is untouched by the per-setting copies.
        self.assertEqual(list(SCORING.spec.settings), ["a", "b", "c"])

    def test_a_setting_its_metrics_cannot_score_is_left_out(self) -> None:
        self.assertEqual(setting_scores(SCORING, {"acc_a": 0.2}), {"a": 0.2})


class OnlineTest(unittest.TestCase):
    def test_a_runs_spread_across_seeds_moves_sigma_toward_it(self) -> None:
        sp = SettingParams(sigma_same=0.2, sigma_new=0.5, mu=0.0, tau=0.5)
        wide = [
            [
                Measurement("a", seed, 50.0 + d, HONEST)
                for seed, d in ((5100, 2.0), (5101, -2.0))
            ]
            for _ in range(10)
        ]
        tight = [
            [Measurement("a", seed, 50.0, HONEST) for seed in (5100, 5101)]
            for _ in range(10)
        ]
        self.assertGreater(online_setting(sp, wide).sigma_new, 1.5)
        self.assertLess(online_setting(sp, tight).sigma_new, 0.5)
        self.assertEqual(online_setting(sp, []).sigma_new, 0.5)

    def test_noise_equal_to_the_same_seed_noise_cannot_fall(self) -> None:
        # Hand-set parameters (and most fitted settings) have sigma_same equal
        # to sigma_new, the floor of the refresh.
        sp = SettingParams(sigma_same=0.9, sigma_new=0.9, mu=0.0, tau=0.5)
        tight = [
            [
                Measurement("a", seed, 50.0 + d, HONEST)
                for seed, d in ((5100, 0.2), (5101, -0.2))
            ]
            for _ in range(20)
        ]
        self.assertEqual(online_setting(sp, tight).sigma_new, 0.9)

    def test_collapses_raise_the_rate_and_keep_the_priors_weight(self) -> None:
        sp = SettingParams(
            sigma_same=0.2,
            sigma_new=0.5,
            mu=0.0,
            tau=0.5,
            collapse_a=0.1,
            collapse_b=4.9,
        )
        runs = [[Measurement("a", 5100 + k, None, HONEST)] for k in range(10)]
        fresh = online_setting(sp, runs)
        self.assertAlmostEqual(fresh.collapse_a + fresh.collapse_b, 5.0)
        self.assertGreater(fresh.collapse_a / 5.0, 0.3)
        params = online_params(Params(settings={"a": sp}), runs)
        self.assertEqual(params.settings["a"], fresh)


class FormatTest(unittest.TestCase):
    def test_params_round_trip_through_json(self) -> None:
        params = Params(settings={"a": SP}, delta=0.2, h=0.9, source="learned")
        again = params_from_json(params_to_json(params))
        self.assertEqual(again, params)

    def test_hand_params_take_the_configured_noise_for_every_seed(self) -> None:
        params = hand_params({"a": 0.4}, {"a": (0.1, 0.6)})
        sp = params.for_setting("a")
        self.assertEqual(
            (sp.sigma_same, sp.sigma_new, sp.mu, sp.tau), (0.4, 0.4, 0.1, 0.6)
        )
        self.assertEqual(params.source, "hand")

    def test_learned_evidence_parameters_load_by_task(self) -> None:
        params = {
            "settings": {
                "a": {"sigma_same": 0.1, "sigma_new": 0.3, "mu": -0.2, "tau": 0.4}
            },
            "h": 0.9,
            "source": "learned",
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "params.json"
            path.write_text(json.dumps({"task-x": params}))
            loaded = load_evidence(str(path), "task-x")
            path.write_text(json.dumps(params))
            single = load_evidence(str(path), "task-y")
        self.assertIsInstance(loaded, Params)
        self.assertEqual(loaded, single)
        self.assertEqual(cast(Params, loaded).for_setting("a").mu, -0.2)
        self.assertEqual(load_evidence("hand", "task-x"), "hand")

    def test_an_evidence_file_without_the_task_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "params.json"
            path.write_text(json.dumps({"other-task": {"settings": {"a": {}}}}))
            with self.assertRaisesRegex(ValueError, "no parameters for t"):
                load_evidence(str(path), "t")
            path.write_text(json.dumps({"t": "hand"}))
            self.assertEqual(load_evidence(str(path), "t"), "hand")


class FamilyPriorTest(unittest.TestCase):
    def test_siblings_pool_and_the_variant_spread_widens_the_prior(self) -> None:
        self.assertIsNone(family_prior([], 0.3))
        pooled = family_prior([(1.0, 0.5), (3.0, 0.5)], 0.3)
        self.assertIsNotNone(pooled)
        if pooled is not None:
            self.assertAlmostEqual(pooled[0], 2.0)
            self.assertAlmostEqual(pooled[1], math.hypot(math.sqrt(0.125), 0.3))
        combined = combine((0.0, 1.0), (2.0, 1.0))
        self.assertAlmostEqual(combined[0], 1.0)
        self.assertAlmostEqual(combined[1], math.sqrt(0.5))

    def test_data_only_ignores_the_prior_and_removes_role_offsets(self) -> None:
        sp = SettingParams(
            sigma_same=0.3, sigma_new=0.5, mu=-5.0, tau=0.1, seed42_bias=0.4
        )
        ms = [
            Measurement("a", 42, 51.4, SEED42),
            Measurement("a", 5100, 51.0),
        ]
        b = data_only(ms, 50.0, sp)
        self.assertAlmostEqual(b.mean, 1.0, places=4)


class CalibrationTest(unittest.TestCase):
    def test_no_probes_keep_the_prior_and_many_pull_toward_the_data(self) -> None:
        self.assertEqual(calibrate([], 0.5), Calibration())
        honest = calibrate([(p, p) for p in (-1.0, 0.0, 1.0, 2.0)] * 5, 0.0)
        self.assertGreater(honest.slope, 0.85)
        optimist = calibrate([(2.0, 0.0), (1.0, -0.2), (3.0, 0.1)] * 5, 0.0)
        self.assertLess(optimist.slope, 0.3)
        self.assertLess(optimist.bias + optimist.slope * 2.0, 0.3)

    def test_a_collapsed_run_is_left_out_like_a_dead_one(self) -> None:
        def cell(predicted: float, effect: float, alive: bool = True) -> dict:
            return {"predicted": predicted, "effect": effect, "alive": alive}

        cells = [cell(0.3, 0.29), cell(0.35, -21.86), cell(0.2, -0.04)]
        cells.append(cell(0.1, -20.0, alive=False))
        self.assertEqual(calibration_pairs(cells), [(0.3, 0.29), (0.2, -0.04)])

    def test_a_held_out_prior_keeps_the_slope_but_not_the_visible_bias(self) -> None:
        cal = Calibration(bias=-0.9, slope=0.5, spread=0.4, pairs=20)
        mean, sd = held_out_prior(cal, 0.4)
        self.assertAlmostEqual(mean, 0.2)
        self.assertAlmostEqual(sd, math.hypot(0.4, 0.9))
