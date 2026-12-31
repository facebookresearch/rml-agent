# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import copy
import json
import re
import sys
import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast, Mapping
from unittest import mock

from reprise import cli, search as search_module
from reprise.cli import run_agent
from reprise.lab import CellHandle, CellJob, CellResult, Unit
from reprise.memory import verdict as record_verdict
from reprise.mlsbench_seam import FAIL_CLOSED_SCORE, resolve_edit_plan, ScoreSpecBundle
from reprise.search import (
    CALL_RETRY_PAUSES,
    final_verdict,
    LLMError,
    ProbeSearch,
    strip_fence,
    ToolCaller,
    validate_code,
    WRITE_TOOL,
)
from reprise.state import fenced, Idea, RepriseSettings

FILE = "pkg/model.py"
ORIGINAL = (
    "import torch\n\n\ndef forward(x):\n    return x * 2\n\n\nprint(forward(1))\n"
)
SLOT = {"filename": FILE, "edit": [{"start": 4, "end": 5}]}


def program(factor: int) -> str:
    return f"def forward(x):\n    return x * {factor}"


def reply(name: str, **arguments: Any) -> dict:
    return {"name": name, "input": arguments}


class FakeSpec:
    def __init__(self, settings: list[str]) -> None:
        self.settings = {name: object() for name in settings}


def mean_accuracy(spec: FakeSpec, record: dict, anchors: Any) -> float:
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


def entry(score: float) -> dict:
    metrics = {f"acc_{s}": score for s in "abc"}
    metrics.update({"elapsed_a": 100.0, "elapsed_b": 50.0, "elapsed_c": 200.0})
    return {"seed_metrics": [metrics], "had_failures": False}


UNITS = [Unit("a", 1.0, 100.0), Unit("b", 1.0, 50.0)]
HELD_OUT_UNIT = Unit("c", 1.0, 200.0)
SECONDS = {"a": 50.0, "b": 30.0, "c": 40.0}


def simulate(job: CellJob) -> CellResult:
    """A run's outcome from the program it ran: ``return x * f`` gains
    ``(f - 2) * 0.2`` points over the reference's ``x * 2``; ``x * 0`` dies."""
    found = re.search(r"return x \* (-?\d+)", job.texts[FILE])
    factor = int(found.group(1)) if found else 2
    shard, unit = job.shard.shard_id, job.unit.label
    if factor == 0:
        return CellResult(shard, unit, job.seed, None, SECONDS[unit], stop="crash")
    accuracy = 50.0 + (factor - 2) * 0.2
    accuracy += 0.1 if job.seed != 42 else 0.0
    return CellResult(shard, unit, job.seed, accuracy, SECONDS[unit])


class FakeBackend:
    def __init__(self) -> None:
        self.jobs: list[CellJob] = []
        self.held_out = False

    def units(self) -> list[Unit]:
        return list(UNITS) + ([HELD_OUT_UNIT] if self.held_out else [])

    def run_cells(self, jobs: Any) -> list[CellResult]:
        self.jobs.extend(jobs)
        return [simulate(job) for job in jobs]

    def start_cell(self, job: CellJob) -> CellHandle:
        self.jobs.append(job)
        return CellHandle(job, job.cell_id, 0.0)

    def cell_done(self, handle: CellHandle) -> bool:
        return True

    def finish_cell(self, handle: CellHandle) -> CellResult:
        return simulate(handle.job)


class FakeTools:
    def __init__(self, workspace: Path, results: list[dict]) -> None:
        self.workspace = workspace
        self.max_tests = 3
        self.test_count = 0
        self.done = False
        self.exp_name = "exp"
        self.seeds = [42]
        self.test_cmd_entries = [
            {"label": "a", "compute": 1.0, "time": "0:10:00"},
            {"label": "b", "compute": 1.0, "time": "0:10:00"},
            {"label": "c", "compute": 1.0, "time": "0:10:00", "hidden": True},
        ]
        self.results: list[dict] = []
        self.results_script = list(results)
        self.submitted: int | None = None
        (workspace / FILE).parent.mkdir(parents=True, exist_ok=True)
        (workspace / FILE).write_text(ORIGINAL)

    def _resolve_workspace_path(self, filename: str) -> Path:
        return self.workspace / filename

    def edit(
        self, op: str, filename: str, content: str, start_line: int, end_line: int
    ) -> str:
        path = self._resolve_workspace_path(filename)
        lines = path.read_text().splitlines()
        lines[start_line - 1 : end_line] = content.splitlines()
        path.write_text("\n".join(lines) + "\n")
        return "ok"

    def test(self) -> str:
        self.test_count += 1
        self.results.append(self.results_script.pop(0))
        return f"[Test #{self.test_count}] ran"

    def latest_test_history_entry(self) -> dict | None:
        return copy.deepcopy(self.results[-1]) if self.results else None

    def submit(self, n: int = -1, _force: bool = False) -> str:
        self.submitted = n
        self.done = True
        return f"[submit] test #{n} final"

    def record_zero_if_no_finals(self) -> None:
        pass


@dataclass
class FakeRunLogger:
    log_dir: Path
    records: list[str] = field(default_factory=list)

    def read_messages(self) -> list[dict]:
        return []

    def reset(self) -> None:
        self.records.append("reset")

    def log_initial_prompt(self, prompt: str) -> None:
        self.records.append("prompt")

    def _append(self, record: dict) -> None:
        self.records.append("meta")

    def log_assistant(self, step: int, tool_use: dict) -> None:
        self.records.append("assistant")

    def log_tool_result(self, step: int, result: str, meta: Any = None) -> None:
        self.records.append("result")

    def log_file_snapshot(self, step: int, filename: str, content: str) -> None:
        self.records.append("snapshot")


@dataclass
class FakeLeaderboard:
    records: list[dict]

    def all_records(self) -> list[dict]:
        return list(self.records)


@dataclass
class FakeAgent:
    tools: FakeTools
    logger: FakeRunLogger
    settings: RepriseSettings
    project_root: Path
    llm_client: Any
    plan: Any = field(default_factory=lambda: resolve_edit_plan([SLOT], "t"))
    task_name: str = "t"
    config_task: dict = field(default_factory=lambda: {"baselines": {"ce": {}}})
    leaderboard: Any = field(default_factory=lambda: FakeLeaderboard([BASELINE_ROW]))
    evaluator: Any = None
    summaries: list[tuple[dict | None, str | None]] = field(default_factory=list)
    global_config: dict = field(default_factory=dict)

    def setup_workspace(self) -> None:
        pass

    def build_initial_prompt(self) -> str:
        return "# Task: t\n\nDo better.\n## Your Budget\n- tools"

    def _write_run_summary(self, *, extra: Any = None, error: Any = None) -> None:
        self.summaries.append((extra, error))


UNIT_SECONDS = {"a": 100.0, "b": 50.0, "c": 200.0}
NOVELTY_RULES = "# What counts as a contribution\n\nPropose a new method.\n"
"""Stands in for the rules ``cli`` reads from an installed MLS-Bench."""


class ToolClient:
    """A model stand-in that answers each tool from its own queue."""

    def __init__(self, replies: dict[str, list[dict]]) -> None:
        self.replies = {k: list(v) for k, v in replies.items()}
        self.requests: list[tuple[str, str]] = []
        self._last_usage: dict | None = None

    def call(self, messages: list[dict], tools: list[dict], system: str) -> Any:
        name = tools[0]["name"]
        self.requests.append((name, messages[-1]["content"]))
        queue = self.replies.get(name) or []
        return queue.pop(0) if queue else None


PROBE_ROWS = [
    {
        "model": "baseline:ce",
        "seed": "mean",
        "acc_a": 50.0,
        "acc_b": 50.0,
        "acc_c": 50.0,
    },
    {
        "model": "baseline:weak",
        "seed": "mean",
        "acc_a": 49.0,
        "acc_b": 49.0,
        "acc_c": 49.0,
    },
]


def run_probe(
    tmp: Path,
    client: ToolClient,
    budget: float = 600.0,
    global_config: dict | None = None,
    backend: FakeBackend | None = None,
    visible: ScoreSpecBundle | None = None,
    **settings: Any,
) -> tuple[FakeAgent, dict, FakeBackend]:
    """``visible``: the score over the settings shown to the agent, the first spec
    ``run_agent`` loads, where MLS-Bench leaves the hidden ones out; by default every
    spec is ``SCORING``."""
    backend = backend if backend is not None else FakeBackend()
    specs = [visible] if visible is not None else []

    def make(**kwargs: Any) -> FakeBackend:
        backend.held_out = kwargs.get("held_out", False)
        return backend

    agent = FakeAgent(
        tools=FakeTools(tmp / "ws", [entry(0.8)]),
        logger=FakeRunLogger(tmp / "logs"),
        settings=RepriseSettings(
            gpu_budget_seconds=budget, unit_seconds=UNIT_SECONDS, **settings
        ),
        project_root=tmp,
        llm_client=cast(Any, client),
        config_task={"baselines": {"ce": {}, "weak": {}}},
        leaderboard=FakeLeaderboard(PROBE_ROWS),
        global_config=dict(global_config or {}),
    )
    with (
        mock.patch.object(
            cli,
            "load_visible_score_spec",
            side_effect=lambda *_, **__: specs.pop(0) if specs else SCORING,
        ),
        mock.patch.object(cli, "SchedulerBackend", make),
        mock.patch.object(cli, "novelty_rules", lambda: NOVELTY_RULES),
        mock.patch.object(search_module, "ASYNC_POLL_SECONDS", 0.0),
    ):
        summary = run_agent(agent)
    return agent, summary, backend


BASELINE = "baseline_reference"


def probe_search(tmp: Path, **settings: Any) -> ProbeSearch:
    """A ProbeSearch as ``run_probe`` builds it, its lab set up, before it searches."""
    found: list[ProbeSearch] = []

    def hold(search: ProbeSearch) -> None:
        search.lab.setup()
        search.set_visible()
        found.append(search)

    with mock.patch.object(ProbeSearch, "run", hold):
        run_probe(tmp, ToolClient({}), **settings)
    return found[0]


def add_candidate(
    search: ProbeSearch,
    idea_id: str,
    runs: Mapping[tuple[str, int], float],
    predicted: float = 0.5,
) -> Idea:
    """A written candidate with ``runs`` (setting, seed) -> accuracy; at or below 10
    a run collapsed."""
    idea = Idea(
        idea_id=idea_id,
        title=idea_id,
        code=program(10 + len(search.ideas)),
        predicted={}
        if idea_id == BASELINE
        else dict.fromkeys(search.scored, predicted),
        status="probed",
    )
    for (setting, seed), acc in runs.items():
        idea.cells.append(
            {
                "setting": setting,
                "seed": seed,
                "predicted": idea.predicted.get(setting),
                "accuracy": acc,
                "effect": round(acc - search.best[setting], 3),
                "alive": True,
                "gpu_seconds": UNIT_SECONDS[setting],
                **({"verify": True} if seed != 42 else {}),
            }
        )
    search.ideas.append(idea)
    return idea


def at(seed: int, a: float, b: float) -> dict[tuple[str, int], float]:
    return {("a", seed): a, ("b", seed): b}


def program_block(prompt: str) -> str:
    """What a re-prediction prompt shows as the program to predict."""
    body = prompt.split("# The program to predict\n\n", 1)[1]
    return body.split("\n\n# Similar programs", 1)[0]


LONG = "\n".join(
    ["def forward(h0):"]
    + [f"    h{k} = layer{k}(h{k - 1}) * {k}" for k in range(1, 21)]
    + ["    return h20"]
)


class ProbeSearchTest(unittest.TestCase):
    def search(self, **settings: Any) -> ProbeSearch:
        return probe_search(
            Path(self.enterContext(tempfile.TemporaryDirectory())), **settings
        )

    def test_a_reprediction_shows_the_program_it_predicts(self) -> None:
        search = self.search()
        add_candidate(search, "x", at(42, 50.5, 50.5))
        add_candidate(search, "y", at(42, 50.2, 50.4))
        idea = Idea(idea_id="z", title="z")
        code = "def forward(x):\n    return x * 97 + 1"
        search.predict_from_records(idea, code)
        prompt = cast(ToolClient, search.caller.client).requests[-1][1]
        records = search.similar_records(idea, code)
        self.assertEqual(len(records), 2)
        self.assertEqual(program_block(prompt), fenced(code))

    def test_a_record_reads_its_clean_mean_and_collapses(self) -> None:
        search = self.search()
        add_candidate(search, "x", {**at(42, 50.5, 1.0), **at(5100, 50.7, 50.4)})
        idea = Idea(idea_id="z", title="z")
        search.predict_from_records(idea, "def forward(x):\n    return x * 97")
        prompt = cast(ToolClient, search.caller.client).requests[-1][1]
        line = next(
            line.removeprefix("Measured test accuracy: ")
            for line in prompt.splitlines()
            if line.startswith("Measured test accuracy: ")
        )
        self.assertEqual(
            line, "a 50.60 (mean of 2 run(s)); b 50.40 (mean of 1 run(s), 1 collapsed)"
        )
        record = {"runs": {"a": ([], 2), "b": ([50.25], 0)}}
        self.assertEqual(
            ProbeSearch.measured_text(record),
            "a no clean run (2 collapsed); b 50.25 (mean of 1 run(s))",
        )

    def test_counts_skip_a_held_out_setting_no_probe_runs(self) -> None:
        search = self.search()
        self.assertEqual(search.tested, ["a", "b"])
        self.assertEqual(search.held_out, ["c"])
        up = add_candidate(search, "up", {**at(42, 50.6, 50.6), **at(5100, 50.6, 50.6)})
        down = add_candidate(
            search, "down", {**at(42, 48.0, 48.0), **at(5100, 48.0, 48.0)}
        )
        # Different programs, not constant variants whose runs would pool.
        down.code = "def forward(x):\n    return torch.tanh(x) * 2"
        display = search.evidence_display_block(show_top_code=False)
        line = next(x for x in display.splitlines() if x.startswith("- up "))
        self.assertIn("measured at 1 fresh seed(s), 2 run(s) in all", line)
        self.assertNotIn("not yet confirmed", line)
        down = next(x for x in display.splitlines() if "- down " in x)
        self.assertIn("demoted: P(margin > 0.10) is", down)
        self.assertEqual([i.idea_id for i in search.parent_pool()], ["up"])
        beliefs = search.evidence_beliefs(up, search.calibration())
        self.assertEqual(set(beliefs), {"a", "b", "c"})
        self.assertEqual(
            record_verdict(beliefs, search.params_now(), ["a", "b"]).tier, "promote"
        )

    def test_a_parent_lists_a_held_out_setting_a_probe_runs_once(self) -> None:
        search = self.search(
            probe_held_out_runs=True,
            visible=ScoreSpecBundle(
                spec=FakeSpec(["a", "b"]), anchors=None, score_record=mean_accuracy
            ),
        )
        self.assertEqual((search.held_out, search.held_out_runs), (["c"], ["c"]))
        idea = add_candidate(search, "x", {**at(42, 50.6, 50.4), ("c", 42): 50.2})
        self.assertEqual(
            search.parent_results(idea).split("; posterior")[0],
            "measured (accuracy minus the best baseline's): a +0.60 over 1 run(s) at "
            "1 seed(s); b +0.40 over 1 run(s) at 1 seed(s); c +0.20 over 1 run(s) at "
            "1 seed(s)",
        )

    def test_the_baseline_table_says_whether_its_rows_are_seed_means(self) -> None:
        self.assertTrue(all(row["seed"] == "mean" for row in PROBE_ROWS))
        self.assertEqual(
            self.search().baseline_block().splitlines()[0],
            "# Baselines (mean test accuracy over seeds) and how the score reads them",
        )
        with mock.patch.object(
            sys.modules[__name__],
            "PROBE_ROWS",
            [{**row, "seed": "42"} for row in PROBE_ROWS],
        ):
            self.assertEqual(
                self.search().baseline_block().splitlines()[0],
                "# Baselines (test accuracy, seed 42) and how the score reads them",
            )

    def written(self, search: ProbeSearch, idea_id: str, code: str) -> Idea:
        idea = add_candidate(search, idea_id, at(42, 50.4, 50.4))
        idea.code = code
        return idea

    def test_variants_differ_only_in_constants_and_twins_count_once(self) -> None:
        search = self.search()
        x = self.written(search, "x", LONG)
        self.written(search, "constants", LONG.replace("* 3\n", "* 30\n"))
        self.written(
            search,
            "added",
            LONG.replace("    return h20", "    h20 = h20.relu()\n    return h20"),
        )
        self.written(search, "twin", LONG.replace("    return h20", "    return  h20"))
        self.assertEqual([i.idea_id for i in search.variant_siblings(x)], ["constants"])

    def test_a_copied_twin_run_is_judged_against_the_candidates_own_prior(
        self,
    ) -> None:
        search = self.search(probe_slots=4)
        x = add_candidate(search, "x", {("a", 42): 50.5}, predicted=-3.0)
        x.cells[0].update(prior=-3.0, surprise=3.5)
        twin = Idea(
            idea_id="w",
            title="w",
            code=x.code + "\n",
            predicted=dict.fromkeys(search.scored, -3.0),
            status="probed",
        )
        search.ideas.append(twin)
        self.assertEqual(search.launch("probe", twin, ["a"], 42, 0.0), 1)
        cell = twin.cells[0]
        self.assertNotEqual(cell["surprise"], 3.5)
        self.assertEqual(cell["effect"], 0.5)
        self.assertTrue(cell["copied"])

    def test_the_report_leaves_out_the_measured_baseline(self) -> None:
        search = self.search()
        add_candidate(search, BASELINE, at(42, 53.0, 53.0))
        add_candidate(search, "x", {**at(42, 51.0, 51.0), **at(5100, 51.0, 51.0)})
        add_candidate(search, "y", at(42, 50.5, 50.5))
        params = search.evidence
        assert params is not None
        rows = search.display_rows(params, search.ideas, search.calibration())
        self.assertEqual(rows[0][2].idea_id, BASELINE)
        top = [e["idea"] for e in search.report_summary()["top"]]
        self.assertEqual(top, ["x", "y"])


class PromptLogTest(unittest.TestCase):
    def test_prompts_go_into_the_call_log_only_when_asked(self) -> None:
        tool = {"name": "t", "description": "d", "input_schema": {"type": "object"}}
        for on in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "calls.jsonl"
                caller = ToolCaller(
                    ToolClient({"t": [reply("t", x=1)]}), log_path=path, log_prompts=on
                )
                self.assertEqual(caller.ask("the prompt", tool, lambda r: ""), {"x": 1})
                record = json.loads(path.read_text().splitlines()[0])
            self.assertEqual(record.get("prompt"), "the prompt" if on else None)
            self.assertEqual(record["reply"], {"x": 1})


class PermanentFault(RuntimeError):
    """What a client raises for a request no retry will fix."""

    retryable = False


class ScriptedClient:
    """MLS-Bench's client as the agent sees it: scripted tool calls, or None."""

    def __init__(self, replies: list[Any]) -> None:
        self.replies = list(replies)
        self.requests: list[tuple[str, str]] = []
        self._last_usage: dict | None = None

    def call(self, messages: list[dict], tools: list[dict], system: str) -> Any:
        self.requests.append((tools[0]["name"], messages[-1]["content"]))
        answer = self.replies.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        self._last_usage = {"prompt_tokens": 10, "completion_tokens": 5}
        return answer

    @property
    def tools_asked(self) -> list[str]:
        return [name for name, _ in self.requests]


class ToolCallerTest(unittest.TestCase):
    def test_a_bad_reply_is_re_asked_with_the_problem_named(self) -> None:
        client = ScriptedClient(
            [
                None,
                reply("write_program", code=""),
                reply("write_program", code="x = 1"),
            ]
        )
        caller = ToolCaller(client)
        answer = caller.ask("prompt", WRITE_TOOL, validate_code)
        self.assertEqual(answer["code"], "x = 1")
        self.assertIn("made no `write_program` call", client.requests[1][1])
        self.assertIn("`code` is empty", client.requests[2][1])
        self.assertEqual(caller.stats.calls, 3)

    def test_three_bad_replies_raise(self) -> None:
        caller = ToolCaller(ScriptedClient([None, None, None]))
        with self.assertRaises(LLMError):
            caller.ask("prompt", WRITE_TOOL, validate_code)
        self.assertEqual(caller.stats.failures, 1)

    def test_a_transport_fault_is_retried_after_a_pause(self) -> None:
        pauses: list[float] = []
        caller = ToolCaller(
            ScriptedClient([RuntimeError("503"), reply("write_program", code="x = 1")]),
            sleep=pauses.append,
        )
        answer = caller.ask("prompt", WRITE_TOOL, validate_code)
        self.assertEqual(answer["code"], "x = 1")
        self.assertEqual(pauses, [CALL_RETRY_PAUSES[0]])

    def test_a_fault_the_client_calls_permanent_is_not_retried(self) -> None:
        pauses: list[float] = []
        caller = ToolCaller(
            ScriptedClient([PermanentFault("model_not_found")]), sleep=pauses.append
        )
        with self.assertRaisesRegex(LLMError, "model_not_found"):
            caller.ask("prompt", WRITE_TOOL, validate_code)
        self.assertEqual(pauses, [])

    def test_calls_are_logged_one_json_line_each(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "calls.jsonl"
            caller = ToolCaller(
                ScriptedClient([None, reply("write_program", code="x = 1")]),
                log_path=log,
            )
            caller.ask("prompt", WRITE_TOOL, validate_code)
            lines = log.read_text().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn('"attempt": 2', lines[1])


class FinalVerdictTest(unittest.TestCase):
    def test_no_score_is_dead(self) -> None:
        self.assertEqual(final_verdict(None, {}, 0.5), "dead")
        self.assertEqual(final_verdict(FAIL_CLOSED_SCORE, {}, 0.5), "dead")

    def test_a_non_positive_mean_effect_is_dropped(self) -> None:
        self.assertEqual(final_verdict(0.6, {"a": 0.1, "b": -0.2}, 0.5), "dropped")

    def test_one_or_two_settings_must_not_lose_anywhere(self) -> None:
        self.assertEqual(final_verdict(0.6, {"a": 0.1, "b": 0.0}, 0.5), "kept")
        self.assertEqual(final_verdict(0.6, {"a": 0.3, "b": -0.01}, 0.5), "dropped")

    def test_three_or_more_settings_need_a_t_statistic_of_one(self) -> None:
        self.assertEqual(
            final_verdict(0.6, {"a": 0.1, "b": 0.1, "c": 0.1}, 0.5), "kept"
        )
        self.assertEqual(
            final_verdict(0.6, {"a": 0.2, "b": 0.05, "c": 0.02}, 0.5), "kept"
        )
        self.assertEqual(
            final_verdict(0.6, {"a": 0.2, "b": -0.1, "c": 0.05}, 0.5), "dropped"
        )

    def test_without_per_setting_effects_the_overall_score_decides(self) -> None:
        self.assertEqual(final_verdict(0.6, {}, 0.5), "kept")
        self.assertEqual(final_verdict(0.4, {}, 0.5), "dropped")
        self.assertEqual(final_verdict(0.4, {}, None), "kept")


class HelpersTest(unittest.TestCase):
    def test_a_fenced_reply_is_unwrapped(self) -> None:
        self.assertEqual(strip_fence("```python\nx = 1\n```"), "x = 1\n")
        self.assertEqual(strip_fence("x = 1"), "x = 1\n")
