# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""End-to-end goldens of the search as the paper's runs ran it (§4.1-§4.5).

A toy task with cv-sample-weighting's three settings (the third held out) runs under
the paper's command line: the slotted loop with 8 training slots and 2 model workers,
hand-set or fitted reliability parameters. The fakes make the run deterministic: a
run ends after a number of polls fixed by its id, its accuracy follows from its
program and seed, and a model request is answered when it is submitted and seen to
return on a poll fixed by its submission order. Pinned are every prompt sent, in
order; every run started, in order; and the decisions: the verifications, the final
choice, the submitted program and the run's report. What is not pinned is the thread
timing of a real run, which this schedule is one instance of.

A narrower golden goes with them: what the search shows the LLM and reports for a
fixed set of candidates of every kind (``SnapshotGoldenTest``).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import re
import tempfile
import unittest
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, cast
from unittest import mock

from reprise import cli, search as search_module
from reprise.cli import build_parser, check_args, run_agent, settings_from_args
from reprise.lab import CellHandle, CellJob, CellResult, Unit
from reprise.mlsbench_seam import resolve_edit_plan, ScoreSpecBundle
from reprise.search import ProbeSearch
from reprise.state import Idea

DATA = Path(__file__).resolve().parent / "data"
TASK = "cv-sample-weighting"
VISIBLE = ("resnet32-cifar10lt", "resnet32-cifar100lt")
HELD_OUT = "vgg16bn-cifar100lt"
SETTINGS = (*VISIBLE, HELD_OUT)
SEED = 42
NOVELTY_RULES = "# What counts as a contribution\n\nPropose a new method.\n"
"""Stands in for the rules ``cli`` reads from an installed MLS-Bench."""
UNIT_SECONDS = {VISIBLE[0]: 556.0, VISIBLE[1]: 519.0, HELD_OUT: 464.0}
NOISE = {VISIBLE[0]: 0.67, VISIBLE[1]: 0.69, HELD_OUT: 0.34}
GAIN = {VISIBLE[0]: 0.4, VISIBLE[1]: 0.3, HELD_OUT: 0.2}
BASELINES = {
    "balanced_softmax": (72.125, 40.055, 45.34),
    "effective_number": (73.69, 36.035, 45.535),
    "inverse_freq": (73.17, 38.515, 45.14),
}
ROWS = [
    {
        "model": f"baseline:{name}",
        "seed": "mean",
        "is_final": "true",
        **{f"test_acc_{s}": acc for s, acc in zip(SETTINGS, accs)},
    }
    for name, accs in BASELINES.items()
]
BEST = {s: max(float(r[f"test_acc_{s}"]) for r in ROWS) for s in SETTINGS}
WORST = {s: min(float(r[f"test_acc_{s}"]) for r in ROWS) for s in SETTINGS}

FILE = "pytorch-vision/custom_weighting.py"
ORIGINAL = (
    "import torch\n\n\ndef forward(x):\n    return x * 2\n\n\nprint(forward(1))\n"
)
SLOT = {"filename": FILE, "edit": [{"start": 4, "end": 5}]}
TASK_PROMPT = (
    f"# Task: {TASK}\n\nReweight the training samples of a long-tailed classification "
    "task so that rare classes are learned as well as frequent ones.\n"
    "## Your Budget\n- tools"
)

# The paper's command line for cv-sample-weighting, at a smaller budget.
PAPER_ARGV = [
    TASK,
    "--model",
    "provider/model",
    "--config",
    "agent.yaml",
    "--gpu-budget-seconds",
    "40000",
    "--probe-noise",
    "1.2",
    *(f"--probe-noise-setting={s}={NOISE[s]}" for s in SETTINGS),
    *(f"--unit-seconds={s}={UNIT_SECONDS[s]:g}" for s in SETTINGS),
    "--probe-slots",
    "8",
    "--llm-workers",
    "2",
    "--probe-held-out-runs",
    "--log-prompts",
]


def argv(evidence: str, held_out_runs: bool = True) -> list[str]:
    out = [*PAPER_ARGV, "--evidence", evidence]
    return out if held_out_runs else [a for a in out if a != "--probe-held-out-runs"]


def reply(name: str, **arguments: Any) -> dict[str, Any]:
    return {"name": name, "input": arguments}


# -- the task ------------------------------------------------------------------


@dataclass
class Spec:
    settings: dict[str, object]


def anchored(spec: Spec, record: dict, anchors: Any) -> float:
    """The geometric mean over the spec's settings of each one's anchored score: 0 at
    the worst baseline, 0.5 at the best, rising toward 1 at 100% above it."""
    values = []
    for name in spec.settings:
        acc = float(record[f"test_acc_{name}"])
        best, worst = BEST[name], WORST[name]
        if acc >= best:
            score = 0.5 + 0.5 * (acc - best) / (100.0 - best)
        else:
            score = 0.5 * (acc - worst) / (best - worst)
        values.append(max(score, 0.01))
    return math.exp(sum(math.log(v) for v in values) / len(values))


def scoring(settings: tuple[str, ...]) -> ScoreSpecBundle:
    return ScoreSpecBundle(
        spec=Spec(dict.fromkeys(settings, object())),
        anchors=None,
        score_record=anchored,
    )


def accuracy(code: str, setting: str, seed: int) -> float | None:
    """A run's test accuracy: ``* f`` gains on a setting up to a point and loses past
    it, ``+ g`` trades one setting for the others, ``* 0`` dies, ``* 9`` and above
    collapse to chance at the task's seed on the second setting; None if it dies."""
    text = " ".join(code.split())
    found = re.search(r"\* ?(\d+)", text)
    factor = int(found.group(1)) if found else 2
    found = re.search(r"\+ ?(\d+)", text)
    shift = int(found.group(1)) if found else 0
    if factor == 0:
        return None
    if factor >= 9 and seed == SEED and setting == VISIBLE[1]:
        return 1.0
    effect = GAIN[setting] * (factor - 2) - 0.06 * (factor - 2) ** 2
    effect += (0.25 if setting == VISIBLE[1] else -0.15) * shift
    noise = random.Random(f"{text}|{setting}|{seed}").gauss(0.0, NOISE[setting])
    return round(BEST[setting] + effect + noise + (0.15 if seed == SEED else 0.0), 3)


def seconds(code: str, setting: str, seed: int) -> float:
    text = " ".join(code.split())
    jitter = random.Random(f"t|{text}|{setting}|{seed}").random()
    return round(UNIT_SECONDS[setting] * (0.95 + 0.1 * jitter), 1)


def outcome(job: CellJob) -> CellResult:
    code, setting = job.texts[FILE], job.unit.label
    acc = accuracy(code, setting, job.seed)
    took = seconds(code, setting, job.seed)
    if acc is None:
        return CellResult(
            job.shard.shard_id,
            setting,
            job.seed,
            None,
            took,
            stop="nan",
            output="Traceback (most recent call last):\nFloatingPointError: loss is nan",
        )
    return CellResult(job.shard.shard_id, setting, job.seed, acc, took)


class GoldenBackend:
    """Runs submitted one at a time that end after 1-3 polls, set by their ids, or a
    batch run to the end at once."""

    def __init__(self) -> None:
        self.jobs: list[tuple[str, int, str]] = []
        self.running: dict[str, int] = {}
        self.held_out = False

    def units(self) -> list[Unit]:
        shown = SETTINGS if self.held_out else VISIBLE
        return [Unit(s, 1.0, UNIT_SECONDS[s]) for s in shown]

    def run_cells(self, jobs: list[CellJob]) -> list[CellResult]:
        self.jobs.extend((job.cell_id, job.seed, "batch") for job in jobs)
        return [outcome(job) for job in jobs]

    def start_cell(self, job: CellJob) -> CellHandle:
        self.jobs.append((job.cell_id, job.seed, "slot"))
        self.running[job.cell_id] = 1 + sum(map(ord, job.cell_id)) % 3
        return CellHandle(job, job.cell_id, 0.0)

    def cell_done(self, handle: CellHandle) -> bool:
        self.running[handle.token] -= 1
        return self.running[handle.token] <= 0

    def finish_cell(self, handle: CellHandle) -> CellResult:
        del self.running[handle.token]
        return outcome(handle.job)


class GoldenTools:
    def __init__(self, workspace: Path, seeds: list[int]) -> None:
        self.workspace = workspace
        self.max_tests = 3
        self.test_count = 0
        self.done = False
        self.exp_name = "exp"
        self.seeds = list(seeds)
        self.test_cmd_entries = [
            {"label": s, "compute": 1.0, "time": "00:59:00", "hidden": s == HELD_OUT}
            for s in SETTINGS
        ]
        self.results: list[dict] = []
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
        code = (self.workspace / FILE).read_text()
        seed_metrics = []
        for seed in self.seeds:
            metrics: dict[str, float] = {}
            for s in SETTINGS:
                acc = accuracy(code, s, seed)
                metrics[f"test_acc_{s}"] = float("nan") if acc is None else acc
                metrics[f"elapsed_{s}"] = seconds(code, s, seed)
            seed_metrics.append(metrics)
        self.results.append({"seed_metrics": seed_metrics, "had_failures": False})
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
class GoldenLogger:
    log_dir: Path

    def read_messages(self) -> list[dict]:
        return []

    def reset(self) -> None:
        pass

    def log_initial_prompt(self, prompt: str) -> None:
        pass

    def _append(self, record: dict) -> None:
        pass

    def log_assistant(self, step: int, tool_use: dict) -> None:
        pass

    def log_tool_result(self, step: int, result: str, meta: Any = None) -> None:
        pass

    def log_file_snapshot(self, step: int, filename: str, content: str) -> None:
        pass


@dataclass
class GoldenLeaderboard:
    def all_records(self) -> list[dict]:
        return copy.deepcopy(ROWS)


@dataclass
class GoldenAgent:
    tools: GoldenTools
    logger: GoldenLogger
    settings: Any
    project_root: Path
    llm_client: Any
    plan: Any = field(default_factory=lambda: resolve_edit_plan([SLOT], TASK))
    task_name: str = TASK
    config_task: dict = field(
        default_factory=lambda: {"baselines": {name: {} for name in BASELINES}}
    )
    leaderboard: Any = field(default_factory=GoldenLeaderboard)
    evaluator: Any = None
    summaries: list[tuple[Any, Any]] = field(default_factory=list)
    global_config: dict = field(default_factory=dict)

    def setup_workspace(self) -> None:
        pass

    def build_initial_prompt(self) -> str:
        return TASK_PROMPT

    def _write_run_summary(self, *, extra: Any = None, error: Any = None) -> None:
        self.summaries.append((extra, error))


# -- the model -----------------------------------------------------------------

FAMILIES = (
    ("class reweighting", "weights by class frequency"),
    ("margin adjustment", "shifts the logits of rare classes"),
    ("resampling", "draws rare classes more often"),
)
PROPOSALS = 6
"""Proposal replies before the model stops answering them."""


def program_for(n: int) -> str:
    factor = 2 + n % 7
    if n % 13 == 5:
        factor = 0
    elif n % 13 == 11:
        factor = 9
    shape = n % 4
    if shape == 0:
        return f"def forward(x):\n    return x * {factor}"
    if shape == 1:
        return f"def forward(x):\n    y = x * {factor}\n    return y + {n % 3}"
    if shape == 2:
        return f"def forward(x):\n    return (x + {n % 2}) * {factor}"
    # The layout of shape 0: a twin of the shape-0 program with the same factor.
    return f"def forward(x):\n    return x  *  {factor}"


class GoldenClient:
    """Answers every tool from the prompt it is sent: families once; ``PROPOSALS``
    batches of hypotheses, the first four of each building on the candidates a refine
    quota lists; each hypothesis's program (one written wrong the first time); a
    re-prediction from the program it is shown."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str]] = []
        self._last_usage: dict | None = None
        self.proposals = 0
        self.programs: dict[str, tuple[int, str]] = {}

    def call(self, messages: list[dict], tools: list[dict], system: str) -> Any:
        name, prompt = tools[0]["name"], messages[-1]["content"]
        self.requests.append((name, prompt))
        answer: Callable[[str], Any] = getattr(self, name)
        return answer(prompt)

    def list_families(self, prompt: str) -> Any:
        return reply(
            "list_families",
            families=[{"name": n, "mechanism": m} for n, m in FAMILIES],
        )

    def propose_hypotheses(self, prompt: str) -> Any:
        if self.proposals >= PROPOSALS:
            return None
        listed = re.findall(r"^## (idea_\d+):", prompt, re.MULTILINE)
        hypotheses = []
        for k in range(8):
            n = self.proposals * 8 + k
            gain = round(-0.4 + 0.25 * (n % 6), 2)
            title = f"h{self.proposals}.{k}"
            self.programs[title] = (n, program_for(n))
            h: dict[str, Any] = {
                "title": title,
                "family": "loss shaping" if n % 5 == 4 else FAMILIES[n % 3][0],
                "rationale": f"mechanism {n}",
                "falsifier": f"no gain on {VISIBLE[n % 2]}",
                "predicted": {
                    VISIBLE[0]: gain,
                    VISIBLE[1]: round(0.8 * gain, 2),
                    HELD_OUT: round(gain / 2, 2),
                },
                "spread": 0.5 if n % 3 else 0.8,
            }
            if listed and k < 4:
                if k == 2 and len(listed) > 1:
                    h.update(action="combine", parents=listed[:2])
                else:
                    pick = (0, 1, 0, -1)[k] if len(listed) > 1 else 0
                    h.update(action="refine", parents=[listed[pick]])
            hypotheses.append(h)
        self.proposals += 1
        return reply(
            "propose_hypotheses",
            hypotheses=hypotheses,
            insight=f"after {self.proposals} batch(es), moderate scaling helps",
        )

    def write_program(self, prompt: str) -> Any:
        found = re.search(r"^Title: (.*)$", prompt, re.MULTILINE)
        n, code = self.programs.get(found.group(1) if found else "", (0, ""))
        code = code or "def forward(x):\n    return x * 3"
        broken = n % 13 == 6 and "rejected before testing" not in prompt
        return reply(
            "write_program",
            code="def forward(x):\n    return x *" if broken else code,
            notes=f"program {n}",
        )

    def predict_outcome(self, prompt: str) -> Any:
        block = prompt.split("# The program to predict\n\n", 1)[1]
        found = re.search(r"\* ?(\d+)", block.split("\n\n#", 1)[0])
        factor = int(found.group(1)) if found else 2
        gain = round(0.3 * (factor - 2) - 0.05 * (factor - 2) ** 2, 2)
        return reply(
            "predict_outcome",
            reasoning="closest to the records with the same factor",
            predicted={
                VISIBLE[0]: gain,
                VISIBLE[1]: gain,
                HELD_OUT: round(gain / 2, 2),
            },
            spread=0.4,
        )


class PolledFuture(Future):
    """A finished future that reports done only on its ``polls``-th check."""

    def __init__(self, polls: int) -> None:
        super().__init__()
        self.polls = polls

    def done(self) -> bool:
        self.polls -= 1
        return self.polls <= 0 and super().done()


class SerialExecutor:
    """Runs each model request when it is submitted, on the calling thread; request
    n is seen to return on poll 1 + n % 3."""

    workers: list[int] = []

    def __init__(self, max_workers: int) -> None:
        SerialExecutor.workers.append(max_workers)
        self.submitted = 0

    def __enter__(self) -> SerialExecutor:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future:
        future = PolledFuture(1 + self.submitted % 3)
        self.submitted += 1
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as exc:  # noqa: BLE001 - delivered through the future
            future.set_exception(exc)
        return future


# -- running -------------------------------------------------------------------


@dataclass
class Run:
    client: GoldenClient
    backend: GoldenBackend
    agent: GoldenAgent
    summary: dict[str, Any]


def run(tmp: Path, args: list[str]) -> Run:
    """The agent's whole run under ``args`` (the command line after the module name),
    with the fakes above in place of MLS-Bench, the scheduler and the model."""
    parser = build_parser()
    parsed = parser.parse_args(args)
    check_args(parser, parsed)
    client, backend = GoldenClient(), GoldenBackend()
    specs = [scoring(VISIBLE), scoring(SETTINGS)]

    def make(**kwargs: Any) -> GoldenBackend:
        backend.held_out = kwargs.get("held_out", False)
        return backend

    with (
        mock.patch.dict(os.environ),
        mock.patch.object(
            cli,
            "load_visible_score_spec",
            side_effect=lambda *_, **__: specs.pop(0),
        ),
        mock.patch.object(cli, "SchedulerBackend", make),
        mock.patch.object(cli, "novelty_rules", lambda: NOVELTY_RULES),
        mock.patch.object(search_module, "ThreadPoolExecutor", SerialExecutor),
        mock.patch.object(search_module, "ASYNC_POLL_SECONDS", 0.0),
    ):
        os.environ.pop("MLSBENCH_SCHEDULER_DIR", None)
        settings = settings_from_args(parser, parsed)
        agent = GoldenAgent(
            tools=GoldenTools(tmp / "ws", [SEED]),
            logger=GoldenLogger(tmp / "logs"),
            settings=settings,
            project_root=tmp,
            llm_client=client,
        )
        summary = run_agent(agent)
    return Run(client, backend, agent, summary)


def digest(value: Any, tmp: Path) -> str:
    text = json.dumps(value, sort_keys=True, default=str).replace(str(tmp), "<tmp>")
    return hashlib.sha256(text.encode()).hexdigest()


def decisions(summary: dict[str, Any]) -> dict[str, Any]:
    extra = summary[cli.AGENT_LABEL]
    found = extra["search"]
    final = found["final"]
    return {
        "verifications": found["probe"]["evidence"]["verifications"],
        "final": {
            k: final[k]
            for k in (
                "idea",
                "candidate",
                "posterior_score",
                "choice_score",
                "reference_score",
                "guard",
            )
        },
        "submitted": extra["best"]["program_id"],
    }


def record(summary: dict[str, Any]) -> dict[str, Any]:
    """What the run reports beyond its decisions: the posterior report, the trajectory
    of every probed candidate and the GPU ledger."""
    found = summary[cli.AGENT_LABEL]["search"]
    return {
        "report": found["probe"]["evidence"]["report"],
        "trajectory": found["probe"]["trajectory"],
        "ledger": found["ledger"],
        "verify_spent": found["probe"]["evidence"]["verify_spent"],
    }


@dataclass(frozen=True)
class Golden:
    requests: int
    prompts: str
    jobs: str
    record: str
    decisions: dict[str, Any]


GOLDEN: dict[str, Golden] = {
    "hand": Golden(
        requests=92,
        prompts="f56c01cf6f432abb07b0f00cd8ca4cba8a63f6207c00ffbd3551eb6f2dd3cf2b",
        jobs="54920a9fe7830f01faa6590b389c867888a68c97cf6469bb88c584d7fc44bb14",
        record="17caa7c6d9d9deed4bcd7db99ba70fba72635d5f055f846afd1d73f7e8646040",
        decisions={
            "verifications": [
                "idea_2@5100",
                "idea_2@5101",
                "idea_3@5100",
                "idea_3@5101",
                "idea_4@5100",
                "idea_9@5100",
                "idea_9@5101",
            ],
            "final": {
                "idea": "idea_4",
                "candidate": "idea_4",
                "posterior_score": 0.5073,
                "choice_score": 0.4696,
                "reference_score": 0.4294,
                "guard": "",
            },
            "submitted": "idea_4",
        },
    ),
    "fitted": Golden(
        requests=55,
        prompts="1d0ae9ea06fb26ff2ed77b54d9d24289f93a615541e96d0fb1b9f33db5a668b7",
        jobs="af9ff22ffa92fb9eff4f17456f867ccb32fd66f082cad0f59d2cb2e4f99d190a",
        record="11135859c3428a67be282a04234c279383a0235f745ac050ffc648dc663b07e6",
        decisions={
            "verifications": [
                "idea_2@5100",
                "idea_2@5101",
                "idea_2@5102",
                "idea_3@5100",
                "idea_3@5101",
                "idea_3@5102",
                "idea_4@5100",
            ],
            "final": {
                "idea": "idea_4",
                "candidate": "idea_4",
                "posterior_score": 0.5062,
                "choice_score": 0.4815,
                "reference_score": 0.2877,
                "guard": "",
            },
            "submitted": "idea_4",
        },
    ),
    "hand_no_held_out_runs": Golden(
        requests=55,
        prompts="a63459227391b068a2a9e67d0b7c7c31d958f05401e16c3320f21f5007c84f59",
        jobs="b0cd1836a6b79714f15e64cee08dde2a02aeecf71f14d57100f9880c86155648",
        record="239d5e4affece0ed8a9f80b6b509751f1d6445fe97f94016e770825fda6d1172",
        decisions={
            "verifications": ["idea_3@5100", "idea_4@5100"],
            "final": {
                "idea": "idea_4",
                "candidate": "idea_4",
                "posterior_score": 0.5066,
                "choice_score": 0.4598,
                "reference_score": 0.4976,
                "guard": "",
            },
            "submitted": "idea_4",
        },
    ),
}
"""Recorded with the code the paper's runs used, with ``NOVELTY_RULES`` in place of
MLS-Bench's rules."""


class SlottedGoldenTest(unittest.TestCase):
    maxDiff = None

    def check(self, name: str, args: list[str]) -> Run:
        with tempfile.TemporaryDirectory() as tmp:
            SerialExecutor.workers.clear()
            done = run(Path(tmp), args)
            got = Golden(
                requests=len(done.client.requests),
                prompts=digest(done.client.requests, Path(tmp)),
                jobs=digest(done.backend.jobs, Path(tmp)),
                record=digest(record(done.summary), Path(tmp)),
                decisions=decisions(done.summary),
            )
        self.assertEqual(SerialExecutor.workers, [2])
        self.assertEqual(got, GOLDEN[name])
        return done

    def test_hand_parameters(self) -> None:
        self.check("hand", argv("hand"))

    def test_fitted_parameters(self) -> None:
        self.check("fitted", argv(str(DATA / f"{TASK}.json")))

    def test_hand_parameters_without_held_out_runs(self) -> None:
        self.check("hand_no_held_out_runs", argv("hand", held_out_runs=False))


def search_of(tmp: Path, args: list[str]) -> ProbeSearch:
    """The search ``run`` builds, its lab set up, before it searches."""
    found: list[ProbeSearch] = []

    def hold(search: ProbeSearch) -> None:
        search.lab.setup()
        search.set_visible()
        found.append(search)

    with mock.patch.object(ProbeSearch, "run", hold):
        run(tmp, args)
    return found[0]


def add(
    search: ProbeSearch,
    idea_id: str,
    runs: dict[tuple[str, int], float | None],
    code: str,
) -> Idea:
    """A written candidate with ``runs`` (setting, seed) -> accuracy, None if it died."""
    baseline = idea_id == "baseline_reference"
    idea = Idea(
        idea_id=idea_id,
        title=idea_id,
        code=code,
        predicted={} if baseline else dict.fromkeys(search.scored, 0.5),
        status="probed",
    )
    for (setting, seed), acc in runs.items():
        idea.cells.append(
            {
                "setting": setting,
                "seed": seed,
                "predicted": idea.predicted.get(setting),
                "accuracy": acc,
                "effect": -20.0 if acc is None else round(acc - BEST[setting], 3),
                "alive": acc is not None,
                "gpu_seconds": UNIT_SECONDS[setting],
                **({"verify": True} if seed != SEED else {}),
            }
        )
    search.ideas.append(idea)
    return idea


def at(seed: int, *margins: float) -> dict[tuple[str, int], float | None]:
    return {(s, seed): round(BEST[s] + m, 3) for s, m in zip(SETTINGS, margins)}


def snapshot(search: ProbeSearch) -> dict[str, Any]:
    """A search holding one candidate of each kind the record, the parent summaries
    and the report treat apart, and what it shows the LLM and reports."""
    ops = ("relu", "tanh", "sigmoid", "softplus", "gelu", "silu", "mish", "elu")
    code = {
        op: f"def forward(x):\n    y = torch.{op}(x)\n    return y * x + {op}_shift(y)\n"
        for op in ops
    }
    add(search, "baseline_reference", at(SEED, 0.2, 0.2, 0.1), code["relu"])
    add(
        search,
        "x",
        {**at(SEED, 1.5, 1.4, 0.3), **at(5100, 1.3, 1.2, 0.2)},
        code["tanh"],
    )
    y = add(search, "y", at(SEED, 1.8, 1.6, 0.4), code["sigmoid"])
    y.action, y.parents = "update", ["x"]
    collapsed = {(VISIBLE[1], 5100): 1.0, (VISIBLE[1], 5101): 1.0}
    add(
        search,
        "z",
        {
            **at(SEED, 2.0, 2.0, 0.5),
            (VISIBLE[0], 5100): BEST[VISIBLE[0]] + 1.9,
            **collapsed,
        },
        code["softplus"],
    )
    add(
        search,
        "d",
        {**at(SEED, -2.0, -2.0, -1.0), **at(5100, -1.8, -1.9, -0.9)},
        code["gelu"],
    )
    f = add(search, "f", at(SEED, 0.5, 0.5, 0.2), code["silu"])
    f.cells[0]["surprise"] = -3.0
    search.after_probe(f)
    add(search, "partial", {(VISIBLE[0], SEED): BEST[VISIBLE[0]] + 1.0}, code["mish"])
    dead = add(search, "dead", {(VISIBLE[0], SEED): None}, code["elu"])
    dead.status, dead.feedback = "dead", "Traceback: boom"
    add(search, "v", at(SEED, 1.2, 1.1, 0.3), code["tanh"].replace("x + ", "x * 2 + "))
    add(search, "w", at(SEED, 1.1, 1.0, 0.2), code["tanh"].replace("x + ", "x * 3 + "))
    search.final = {"candidate": "x"}
    by_id = {i.idea_id: i for i in search.ideas}
    return {
        "display": search.evidence_display_block(),
        "display_without_code": search.evidence_display_block(show_top_code=False),
        "parents": {k: search.parent_results(by_id[k]) for k in ("x", "y", "z", "d")},
        "refine": search.refine_block(search.refine_parents()),
        "pool": [i.idea_id for i in search.parent_pool()],
        "calibration": search.calibration_block(),
        "propose": search.propose_request()[0],
        "predict": predict_prompt(search, by_id["y"]),
        "report": search.report_summary(),
        "status": {i.idea_id: i.status for i in search.ideas},
    }


def predict_prompt(search: ProbeSearch, idea: Idea) -> str:
    """The prompt re-predicting ``idea`` from similar measured programs."""
    search.predict_from_records(idea, idea.code)
    return cast(GoldenClient, search.caller.client).requests[-1][1]


SNAPSHOT: dict[str, str] = {
    "hand": "c92fd374e3023fd007643e69592b6a37d522366b7ff86bb6a53868f75a752330",
    "fitted": "c9e1fc031b81d6666a3fad5884355fd7417445415e33d32b9a78a1345845a300",
    "hand_no_held_out_runs": (
        "78ecd2efe9e2cda4c6df33b1c01fe98b9849acc3c53604783d47b95c6112f210"
    ),
}
"""Recorded with the code the paper's runs used, with ``NOVELTY_RULES`` in place of
MLS-Bench's rules."""


class SnapshotGoldenTest(unittest.TestCase):
    """What the search shows the LLM and reports, for candidates of every kind."""

    def check(self, name: str, args: list[str]) -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as tmp:
            shown = snapshot(search_of(Path(tmp), args))
            got = digest(shown, Path(tmp))
        self.assertEqual(got, SNAPSHOT[name])
        return shown

    def test_hand_parameters(self) -> None:
        shown = self.check("hand", argv("hand"))
        for word in (
            "demoted",
            "not yet confirmed",
            "collapses",
            "dead",
            "up to constants",
        ):
            self.assertIn(word, shown["display"])
        self.assertEqual(shown["status"]["f"], "falsified")

    def test_fitted_parameters(self) -> None:
        self.check("fitted", argv(str(DATA / f"{TASK}.json")))

    def test_hand_parameters_without_held_out_runs(self) -> None:
        self.check("hand_no_held_out_runs", argv("hand", held_out_runs=False))
