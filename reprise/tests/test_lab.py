# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from reprise.lab import (
    Cell,
    CellLab,
    CellResult,
    check_program,
    parse_run_output,
    program_texts,
    reference_code,
    SchedulerBackend,
    test_gpu_seconds as gpu_seconds_of_test,
)
from reprise.mlsbench_seam import resolve_edit_plan

FILE = "pkg/model.py"
ORIGINAL = (
    "import torch\n\n\ndef forward(x):\n    return x * 2\n\n\nprint(forward(1))\n"
)
SLOT = {"filename": FILE, "edit": [{"start": 4, "end": 5}]}


def program(factor: int) -> str:
    return f"def forward(x):\n    return x * {factor}"


class ProgramTest(unittest.TestCase):
    def test_the_candidate_replaces_the_slot_and_nothing_else(self) -> None:
        plan = resolve_edit_plan([SLOT], "t")
        texts = program_texts(plan, {FILE: ORIGINAL}, program(3))
        self.assertEqual(
            texts[FILE],
            "import torch\n\n\ndef forward(x):\n    return x * 3\n\n\nprint(forward(1))\n",
        )

    def test_a_program_that_does_not_parse_is_caught(self) -> None:
        plan = resolve_edit_plan([SLOT], "t")
        self.assertIn(
            "does not parse", check_program(plan, {FILE: ORIGINAL}, "def f(:")
        )
        self.assertEqual(check_program(plan, {FILE: ORIGINAL}, program(3)), "")

    def test_the_reference_program_is_its_slot_however_long_its_edit_made_it(
        self,
    ) -> None:
        plan = resolve_edit_plan([SLOT], "t")
        for body in ("def forward(x): return x", program(3) + "\n    # longer"):
            reference = ORIGINAL.replace(program(2), body)
            self.assertEqual(
                reference_code(plan, {FILE: ORIGINAL}, {FILE: reference}), body
            )

    def test_two_slots_in_one_file_follow_an_edit_that_lengthened_the_first(
        self,
    ) -> None:
        original = "a = 1\nb = 2\n\nkeep = 0\n\nc = 3\n"
        slots = [
            {"filename": FILE, "edit": [{"start": 1, "end": 2}]},
            {"filename": FILE, "edit": [{"start": 6, "end": 6}]},
        ]
        plan = resolve_edit_plan(slots, "t")
        reference = original.replace(
            "a = 1\nb = 2", "a = 10\n# a longer\n# first slot\nb = 20"
        )
        reference = reference.replace("c = 3", "c = 30")
        code = reference_code(plan, {FILE: original}, {FILE: reference})
        self.assertIn("a = 10\n# a longer\n# first slot\nb = 20", code)
        self.assertIn("c = 30", code)
        self.assertNotIn("keep = 0", code)


class RunOutputTest(unittest.TestCase):
    def test_a_runs_accuracy_and_stop_are_read(self) -> None:
        self.assertEqual(
            parse_run_output("x\nTEST_METRICS: test_acc=72.50, loss=0.9\n", 0),
            (72.5, ""),
        )
        self.assertEqual(
            parse_run_output("TEST_METRICS: test_acc=72.50", 1), (None, "crash")
        )
        self.assertEqual(
            parse_run_output("TEST_METRICS: test_acc=nan", 0), (None, "nan")
        )
        self.assertEqual(parse_run_output("Traceback ...", 1), (None, "crash"))
        self.assertTrue(CellResult("a@1", "a", 42, None, 9.0, stop="nan").dead)
        self.assertFalse(CellResult("a@1", "a", 42, 72.5, 9.0).dead)

    def test_a_tests_gpu_seconds_come_from_its_elapsed_metrics(self) -> None:
        metrics = {"elapsed_a": 100.0, "elapsed_b": 50.0, "acc_a": 1.0}
        entries = [{"label": "a", "compute": 1.0}, {"label": "b", "compute": 2.0}]
        self.assertEqual(gpu_seconds_of_test(metrics, entries, 2), 400.0)


class Scheduler:
    """MLS-Bench's local GPU scheduler, as far as the backend drives it."""

    def __init__(self) -> None:
        self.groups: list[dict] = []

    def submit_group(self, groups: list[dict], name: str, out_dir: Path) -> str:
        self.groups.extend(groups)
        return name

    def wait_for_job(self, job_id: str, timeout: float | None = None) -> str:
        return "TIMEOUT" if timeout is not None and len(self.groups) < 2 else "DONE"

    def read_outputs(self, out_dir: Path, labels: list[str]) -> dict[str, str]:
        return dict.fromkeys(labels, "TEST_METRICS: test_acc=71.25, loss=0.8")

    def read_exit_codes(self, out_dir: Path) -> dict[str, int]:
        return {g["label"]: 0 for g in self.groups}

    def read_elapsed(self, out_dir: Path) -> dict[str, float]:
        return {g["label"]: 120.0 for g in self.groups}


class SchedulerTools:
    """The tools with the local runtime: its scheduler, its test commands and the
    command a test runs, a script that addresses the workspace by its path."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace
        self.test_cmd_entries = [
            {"label": "a", "compute": 1.0, "time": "0:10:00"},
            {"label": "b", "compute": 1.0, "time": "0:10:00"},
            {"label": "c", "compute": 1.0, "time": "0:10:00", "hidden": True},
        ]
        (workspace / FILE).parent.mkdir(parents=True, exist_ok=True)
        (workspace / FILE).write_text(ORIGINAL)
        self.slurm_executor = Scheduler()
        self.script = workspace.parent / "scripts" / "test.sh"
        self.script.parent.mkdir()
        self.script.write_text(
            f"cd {workspace}/pkg && python model.py --data {workspace}2\n"
        )

    def _resolve_workspace_path(self, filename: str) -> Path:
        return self.workspace / filename

    def _build_local_exec_spec(self, entry: dict, seed: int) -> tuple:
        return ["conda", "run", "bash", str(self.script)], None, {"SEED": str(seed)}


class SchedulerBackendTest(unittest.TestCase):
    def test_a_run_is_the_settings_script_on_a_private_copy(self) -> None:
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        tools = SchedulerTools(tmp / "ws")
        plan = resolve_edit_plan([SLOT], "t")
        backend = SchedulerBackend(
            tools=tools, plan=plan, root_dir=tmp / "lab", seed=42, unit_seconds={}
        )
        lab = CellLab(
            backend,
            plan=plan,
            base_texts={FILE: ORIGINAL},
            reference_texts={FILE: ORIGINAL},
            reference_source="the starting code",
            seed=42,
        )
        lab.setup()
        self.assertEqual([u.label for u in lab.units], ["a", "b"])
        self.assertEqual(lab.units[0].seconds, 600.0)
        texts = program_texts(plan, {FILE: ORIGINAL}, program(3))
        handle = lab.start(lab.job("i1/probe a", Cell("a@1", "a"), texts, 42))
        cell = tmp / "lab" / "cells" / "i1_probe_a"
        self.assertEqual((cell / FILE).read_text(), texts[FILE])
        self.assertEqual(
            (cell / "run_cell.sh").read_text(),
            f"cd {cell}/pkg && python model.py --data {tmp}/ws2\n",
        )
        self.assertFalse(lab.done(handle))
        result = lab.finish("probe", handle, "i1")
        self.assertEqual(
            (result.accuracy, result.stop, result.seconds), (71.25, "", 120.0)
        )
        self.assertEqual(lab.ledger.by_kind(), {"probe": 120.0})
