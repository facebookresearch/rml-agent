# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import contextlib
import io
import json
import shlex
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from reprise import cli, run
from reprise.endpoint import request_options, RequestOptions
from reprise.state import RepriseSettings

BUDGET = ("--gpu-budget-seconds", "3600")


def search_argv(tmp: Path, *flags: str) -> list[str]:
    """A ``search --dry-run`` on a task of a checkout under ``tmp``, with ``flags``."""
    return [
        "search",
        "--dry-run",
        "--mlsbench",
        str(tmp / "bench"),
        "--task",
        "cv-classification-loss",
        "--base-url",
        "http://localhost:8000/v1",
        "--model",
        "org/model",
        "--run-dir",
        str(tmp / "run"),
        *flags,
    ]


def dry_run(argv: list[str]) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        status = run.main(argv)
    assert status == 0
    return out.getvalue()


def agent_settings(out: str) -> RepriseSettings:
    """What ``reprise.cli`` makes of the agent command a dry run printed."""
    command = shlex.split(out.strip().splitlines()[-1])
    assert command[:3] == [sys.executable, "-m", "reprise.cli"], command
    parser = cli.build_parser()
    args = parser.parse_args(command[3:])
    cli.check_args(parser, args)
    return cli.settings_from_args(parser, args)


class ConfigTest(unittest.TestCase):
    def test_the_runtime_config_carries_the_default_request_settings(self) -> None:
        config = run.agent_config(
            Path("/bench"),
            provider="local",
            base_url="http://localhost:8000/v1",
            api_key_env="MY_KEY",
            data_root=None,
            conda_prefix="",
        )
        self.assertEqual(request_options(config), RequestOptions())
        self.assertEqual(config["thinking"], run.DEFAULT_THINKING)
        self.assertEqual(
            config["providers"],
            {"local": {"base_url": "http://localhost:8000/v1", "api_key": "${MY_KEY}"}},
        )
        self.assertEqual(config["data_root"], "/bench/vendor/data")
        self.assertNotIn("conda_prefix", config)

    def test_overrides_merge_key_by_key(self) -> None:
        merged = run.merge(
            {"request": {"drop_tool_choice": True, "default_max_tokens": 32000}},
            {"request": {"default_max_tokens": 0}, "hide_hidden": True},
        )
        self.assertEqual(
            merged,
            {
                "request": {"drop_tool_choice": True, "default_max_tokens": 0},
                "hide_hidden": True,
            },
        )


class DryRunTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_a_search_dry_run_prints_and_creates_nothing(self) -> None:
        out = dry_run(search_argv(self.tmp, *BUDGET))
        self.assertEqual(list(self.tmp.iterdir()), [])
        self.assertIn("api_key: ${OPENAI_API_KEY}", out)
        self.assertIn(
            f"MLSBENCH_SCHEDULER_DIR={self.tmp / 'run' / 'search' / 'scheduler'}", out
        )
        command = shlex.split(out.strip().splitlines()[-1])
        self.assertEqual(
            command[3:6], ["cv-classification-loss", "--model", "local/org/model"]
        )
        self.assertEqual(command[7], str(self.tmp / "run" / "agent.yaml"))
        self.assertNotIn("leaderboard replaced", out)

    def test_a_task_given_no_settings_runs_at_the_agents_defaults(self) -> None:
        settings = agent_settings(dry_run(search_argv(self.tmp, *BUDGET)))
        self.assertEqual(settings, RepriseSettings(gpu_budget_seconds=3600.0))

    def test_every_task_setting_reaches_the_agent(self) -> None:
        (self.tmp / "params.json").write_text("{}")
        flags = [
            "--gpu-budget-seconds=106800",
            "--unit-seconds=a=556",
            "--unit-seconds=b=519.5",
            "--probe-noise=1.2",
            "--probe-noise-setting=a=0.67",
            "--probe-held-out-runs",
            "--evidence=params.json",
            "--probe-slots=4",
            "--llm-workers=3",
            "--log-prompts",
        ]
        with contextlib.chdir(self.tmp):
            out = dry_run(search_argv(self.tmp, *flags))
        expected = RepriseSettings(
            gpu_budget_seconds=106800.0,
            unit_seconds={"a": 556.0, "b": 519.5},
            probe_noise=1.2,
            probe_noise_by_setting={"a": 0.67},
            probe_held_out_runs=True,
            evidence=str(self.tmp / "params.json"),
            probe_slots=4,
            llm_workers=3,
            log_prompts=True,
        )
        self.assertEqual(agent_settings(out), expected)

    def test_the_dry_run_names_the_anchors(self) -> None:
        anchors = self.tmp / "anchors.csv"
        anchors.write_text("model\nbaseline:anchor\n")
        out = dry_run(search_argv(self.tmp, *BUDGET, "--anchors", str(anchors)))
        self.assertIn(f"# the task's leaderboard replaced by {anchors}", out)

    def test_bad_settings_are_refused_before_anything_starts(self) -> None:
        for flags in (
            [],
            ["--gpu-budget-seconds", "0"],
            [*BUDGET, "--unit-seconds", "556"],
            [*BUDGET, "--probe-noise-setting", "a=x"],
            [*BUDGET, "--llm-workers", "0"],
            [*BUDGET, "--evidence", str(self.tmp / "missing.json")],
            [*BUDGET, "--anchors", str(self.tmp / "missing.csv")],
        ):
            with (
                self.subTest(flags=flags),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                run.main(search_argv(self.tmp, *flags))
        self.assertEqual(list(self.tmp.iterdir()), [])


class SearchTest(unittest.TestCase):
    def test_a_search_records_its_settings_and_anchors(self) -> None:
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        anchors = tmp / "anchors.csv"
        anchors.write_text("model\nbaseline:anchor\n")
        for given in (None, anchors):
            with self.subTest(anchors=given):
                root = tmp / ("anchored" if given else "plain")
                flags = [*BUDGET, "--unit-seconds", "a=556"]
                flags += ["--anchors", str(given)] if given else []
                argv = [a for a in search_argv(root, *flags) if a != "--dry-run"]
                with mock.patch.object(run, "execute", return_value=0) as execute:
                    self.assertEqual(run.main(argv), 0)
                record = json.loads((root / "run" / "run.json").read_text())
                self.assertEqual(
                    record["anchors"], None if given is None else str(given)
                )
                self.assertEqual(execute.call_args.kwargs["anchors"], given)
                self.assertEqual(record["command"], execute.call_args.kwargs["command"])
                self.assertEqual(record["settings"]["unit_seconds"], {"a": 556.0})
                self.assertEqual(record["settings"]["evidence"], "hand")
                self.assertTrue((root / "run" / "agent.yaml").is_file())


LEADERBOARD_MODULE = """
from pathlib import Path


class Leaderboard:
    def __init__(self, path: Path) -> None:
        self._wal_path = Path(path).with_name("board.wal")
"""


class TaskFilesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.bench = Path(self.enterContext(tempfile.TemporaryDirectory()))
        package = self.bench / "src" / "mlsbench" / "agent"
        package.mkdir(parents=True)
        (package / "leaderboard.py").write_text(LEADERBOARD_MODULE)
        task = self.bench / "tasks" / "t"
        task.mkdir(parents=True)
        self.board, self.wal = task / "leaderboard.csv", task / "board.wal"
        self.board.write_text("model\nbaseline:shipped\n")
        self.wal.write_text("earlier rows\n")
        self.anchors = self.bench / "anchors.csv"
        self.anchors.write_text("model\nbaseline:anchor\n")

    def tearDown(self) -> None:
        for name in [m for m in sys.modules if m.split(".")[0] == "mlsbench"]:
            del sys.modules[name]
        sys.path.remove(str(self.bench / "src"))

    def test_the_anchors_hold_during_the_run_only(self) -> None:
        with run.task_files(self.bench, "t", self.anchors):
            self.assertEqual(self.board.read_text(), "model\nbaseline:anchor\n")
            self.assertFalse(self.wal.exists())
            self.wal.write_text("this run's rows\n")
        self.assertEqual(self.board.read_text(), "model\nbaseline:shipped\n")
        self.assertEqual(self.wal.read_text(), "earlier rows\n")

    def test_without_anchors_the_run_reads_the_tasks_own_board(self) -> None:
        with run.task_files(self.bench, "t", None):
            self.assertEqual(self.board.read_text(), "model\nbaseline:shipped\n")
            self.assertFalse(self.wal.exists())
            self.board.write_text("model\nbaseline:shipped\nreprise:local/m\n")
            self.wal.write_text("this run's rows\n")
        self.assertEqual(self.board.read_text(), "model\nbaseline:shipped\n")
        self.assertEqual(self.wal.read_text(), "earlier rows\n")


FAKE_SCHEDULER = """
import json, os, sys, time
from pathlib import Path

d = Path(os.environ["MLSBENCH_SCHEDULER_DIR"])
(d / "argv.json").write_text(json.dumps(sys.argv[1:]))
(d / "scheduler.pid").write_text(str(os.getpid()))
time.sleep(600)
"""
FAKE_EVALUATE = """
import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass
class TaskResult:
    task: str
    model: str
    score: float


def evaluate_task(task: str, tasks_dir: Path) -> list[TaskResult]:
    with open(tasks_dir / task / "leaderboard.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    agents = [r["model"] for r in rows if not r["model"].startswith("baseline:")]
    baselines = sum(r["model"].startswith("baseline:") for r in rows)
    return [TaskResult(task, m, baselines / 10) for m in agents]
"""
FAKE_AGENT = """
import json, os, shutil
from pathlib import Path

board = Path("tasks/t/leaderboard.csv")
agent = Path("logs/t/local/m__" + os.environ["MLSBENCH_LOG_LABEL"], "agent")
agent.mkdir(parents=True)
shutil.copyfile(board, agent / "board_seen.csv")
board.write_text(board.read_text() + "reprise:local/m,42\\n")
(agent / "summary.json").write_text("{}")
(agent / "messages.jsonl").write_text(json.dumps({"role": "_meta", "exp_name": "exp1"}) + "\\n")
Path("logs/t/exp1").mkdir(parents=True)
Path("logs/t/exp1/train.out").write_text("TEST_METRICS: test_acc=1\\n")
"""
SHIPPED_BOARD = "model,seed\nbaseline:shipped,mean\nbaseline:other,mean\n"
ANCHORS = "model,seed\nbaseline:anchor,mean\n"


class ExecuteTest(unittest.TestCase):
    """A whole ``search`` step over a stand-in MLS-Bench checkout."""

    def setUp(self) -> None:
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.bench = self.tmp / "bench"
        src = self.bench / "src" / "mlsbench"
        for name, text in (
            ("scheduler.py", FAKE_SCHEDULER),
            ("agent/leaderboard.py", LEADERBOARD_MODULE),
            ("scoring/evaluate.py", FAKE_EVALUATE),
        ):
            (src / name).parent.mkdir(parents=True, exist_ok=True)
            (src / name).write_text(text)
        task = self.bench / "tasks" / "t"
        task.mkdir(parents=True)
        (task / "config.json").write_text(json.dumps({"seeds": [42]}))
        (task / "leaderboard.csv").write_text(SHIPPED_BOARD)
        self.anchors = self.tmp / "anchors.csv"
        self.anchors.write_text(ANCHORS)

    def tearDown(self) -> None:
        for name in [m for m in sys.modules if m.split(".")[0] == "mlsbench"]:
            del sys.modules[name]
        sys.path.remove(str(self.bench / "src"))

    def execute(self, anchors: Path | None) -> Path:
        """The run's output directory, after the run left the checkout as it was."""
        python = shutil.which("python3") or sys.executable
        out = self.tmp / "run" / "search"
        with mock.patch("sys.executable", python):
            status = run.execute(
                bench=self.bench,
                task="t",
                model="local/m",
                command=[python, "-c", FAKE_AGENT],
                out=out,
                gpus="0,1",
                anchors=anchors,
            )
        self.assertEqual(status, 0)
        self.assertEqual(
            (self.bench / "tasks" / "t" / "leaderboard.csv").read_text(), SHIPPED_BOARD
        )
        return out

    def test_a_run_leaves_its_results_and_the_checkout_as_it_was(self) -> None:
        out = self.execute(self.anchors)
        self.assertEqual((out / "agent" / "board_seen.csv").read_text(), ANCHORS)
        self.assertIn("reprise:local/m", (out / "leaderboard.csv").read_text())
        self.assertTrue((out / "agent" / "summary.json").is_file())
        self.assertTrue((out / "logs" / "train.out").is_file())
        scores = json.loads((out / "score" / "score.json").read_text())
        self.assertEqual(
            scores, [{"task": "t", "model": "reprise:local/m", "score": 0.1}]
        )
        argv = json.loads((out / "scheduler" / "argv.json").read_text())
        self.assertEqual(argv, ["start", "--daemon", "--ignore-busy", "--gpus", "0,1"])

    def test_without_anchors_the_tasks_board_is_read_and_scored_against(self) -> None:
        out = self.execute(None)
        self.assertEqual((out / "agent" / "board_seen.csv").read_text(), SHIPPED_BOARD)
        scores = json.loads((out / "score" / "score.json").read_text())
        self.assertEqual(
            scores, [{"task": "t", "model": "reprise:local/m", "score": 0.2}]
        )
