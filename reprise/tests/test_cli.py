# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import sys
import types
import unittest
from dataclasses import dataclass
from typing import Any
from unittest import mock

from reprise import cli
from reprise.cli import build_parser, check_args, settings_from_args, strongest_baseline
from reprise.mlsbench_seam import ScoreSpecBundle

SLOT = {"filename": "pkg/model.py", "edit": [{"start": 4, "end": 5}]}


class FakeSpec:
    """The part of an expanded score spec the agent touches: its settings."""

    def __init__(self, settings: list[str]) -> None:
        self.settings = {name: object() for name in settings}


def mean_accuracy(spec: FakeSpec, record: dict, anchors: Any) -> float:
    """A stand-in scorer: the mean over the spec's settings of ``acc_<setting>``."""
    return sum(record[f"acc_{name}"] for name in spec.settings) / len(spec.settings)


SCORING = ScoreSpecBundle(
    spec=FakeSpec(["a", "b", "c"]), anchors=None, score_record=mean_accuracy
)
BASELINE_ROW = {
    "model": "baseline:ce",
    "seed": "mean",
    "acc_a": 0.5,
    "acc_b": 0.5,
    "acc_c": 0.5,
}


@dataclass
class FakeLeaderboard:
    records: list[dict]

    def all_records(self) -> list[dict]:
        return list(self.records)


class ReferenceTest(unittest.TestCase):
    def test_the_strongest_baseline_is_the_reference(self) -> None:
        rows = {
            "ce": BASELINE_ROW,
            "ls": {**BASELINE_ROW, "model": "baseline:ls", "acc_a": 0.8},
        }
        reference = strongest_baseline(SCORING, rows)
        self.assertEqual(reference.source, "leaderboard:ls")
        self.assertAlmostEqual(reference.total or 0.0, 0.6)
        self.assertEqual(reference.settings, {"a": 0.8, "b": 0.5, "c": 0.5})

    def test_no_scorable_row_leaves_no_reference(self) -> None:
        reference = strongest_baseline(SCORING, {"ce": {"model": "baseline:ce"}})
        self.assertEqual(reference.source, "none")
        self.assertIsNone(reference.total)


class CommandLineTest(unittest.TestCase):
    def test_the_command_line_sets_the_task_level_settings(self) -> None:
        parser = build_parser()
        argv = ["cv-sample-weighting", "--model", "m", "--config", "/tmp/c.yaml"]
        args = parser.parse_args(
            [
                *argv,
                "--gpu-budget-seconds",
                "106800",
                "--unit-seconds",
                "resnet32-cifar10lt=556",
                "--probe-noise-setting",
                "resnet32-cifar10lt=0.67",
                "--probe-held-out-runs",
            ]
        )
        check_args(parser, args)
        settings = settings_from_args(parser, args)
        self.assertEqual(settings.gpu_budget_seconds, 106800.0)
        self.assertEqual(settings.unit_seconds, {"resnet32-cifar10lt": 556.0})
        self.assertEqual(settings.probe_noise_by_setting, {"resnet32-cifar10lt": 0.67})
        self.assertTrue(settings.probe_held_out_runs)
        self.assertEqual(
            (settings.evidence, settings.probe_slots, settings.llm_workers),
            ("hand", 8, 2),
        )
        with self.assertRaises(SystemExit):
            check_args(parser, parser.parse_args(argv))


def fake_mlsbench(**modules: Any) -> dict[str, types.ModuleType]:
    """``sys.modules`` entries standing in for MLS-Bench's packages and ``modules``
    (``"agent.base"``-style names to their attributes)."""
    entries = {
        "mlsbench": types.ModuleType("mlsbench"),
        "mlsbench.agent": types.ModuleType("mlsbench.agent"),
    }
    for name, attributes in modules.items():
        module = types.ModuleType(f"mlsbench.{name}")
        vars(module).update(attributes)
        entries[module.__name__] = module
    return entries


class StockAgent:
    """MLS-Bench's BaseAgent as the prompt's baseline table uses it: a setting's
    label looked up as a key of each leaderboard row."""

    def __init__(
        self, task_name: str, global_config: dict, workspace_root: Any = None
    ) -> None:
        self.config_edit = [SLOT]
        self.leaderboard = FakeLeaderboard(
            [{"model": "baseline:ce", "test_acc_resnet56-cifar100": 75.25}]
        )

    def build_initial_prompt(self) -> str:
        (row,) = self.leaderboard.all_records()
        label = "resnet56-cifar100"
        return f"{row[label]:.2f}" if label in row else "N/A"


class MlsBenchHooksTest(unittest.TestCase):
    def test_the_baseline_table_reads_hyphenated_labels(self) -> None:
        modules = fake_mlsbench(**{"agent.base": {"BaseAgent": StockAgent}})
        with mock.patch.dict(sys.modules, modules):
            agent = cli.load_agent_class()("t", {})
        board = agent.leaderboard
        self.assertEqual(agent.build_initial_prompt(), "75.25")
        self.assertIs(agent.leaderboard, board)
        self.assertEqual(StockAgent("t", {}).build_initial_prompt(), "N/A")

    def test_the_client_sends_requests_as_the_paper_runs_did(self) -> None:
        sent: list[dict] = []
        chat = types.SimpleNamespace(
            completions=types.SimpleNamespace(create=lambda **kw: sent.append(kw))
        )
        client = types.SimpleNamespace(client=types.SimpleNamespace(chat=chat))
        modules = fake_mlsbench(**{"agent.models": {"build_client": lambda c: client}})
        with mock.patch.dict(sys.modules, modules):
            built = cli.build_model_client({"model": "local/m"})
        built.client.chat.completions.create(model="local/m", tool_choice="required")
        self.assertEqual(sent, [{"model": "m", "max_tokens": 32000}])
