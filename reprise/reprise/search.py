# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The search (§4.1): the slotted main loop, the LLM's requests and their prompts.

The LLM proposes hypotheses with a predicted margin on every setting, writes the most
promising ones as programs and re-predicts them from similar measured programs;
everything else is rules. Up to ``probe_slots`` training runs go at once, and each
freed slot starts the run worth most per GPU-second (``verification``); every run
enters the measurement model (``measurement``); what the LLM reads, builds on and
submits comes from the posterior (``memory``). Model requests run on worker threads
beside the runs; ideas and measurements change on the loop's thread alone.
"""

from __future__ import annotations

import json
import logging
import math
import random
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from .lab import (
    Cell,
    CellJob,
    CellLab,
    CellResult,
    program_texts,
    reference_code,
    test_gpu_seconds,
)
from .measurement import (
    Calibration,
    COLLAPSE_EFFECT,
    DEAD_EFFECT,
    hand_params,
    MeasurementMixin,
    Params,
    params_to_json,
    PRIOR_SPREAD,
    setting_scores,
)
from .memory import MemoryMixin, PROBE_BATCH, refine_quota_problem
from .mlsbench_seam import (
    FAIL_CLOSED_SCORE,
    feedback_digest,
    numeric_columns,
    ScoreSpecBundle,
    SlotEvaluator,
)
from .state import (
    BASELINE_IDEA,
    fenced,
    Idea,
    InFlight,
    Reference,
    RepriseSettings,
    TaskContext,
)
from .verification import MIN_IMPROVEMENT, VerificationMixin

logger: logging.Logger = logging.getLogger(__name__)

REPLY_ATTEMPTS = 3

CALL_RETRY_PAUSES: tuple[float, ...] = (30.0, 120.0, 300.0)

MAX_UNTESTED_IN_A_ROW = 3
"""Proposal rounds in a row that bring nothing worth a probe before no more are
asked for."""

FEEDBACK_CHARS = 1200

REPAIRS = 2
"""Rewrites a program gets after a static check or the benchmark rejects it."""
REPREDICTIONS = 4
"""Hypotheses of each proposal re-predicted from similar measured programs."""
READY_MARGIN = 2
"""Written candidates kept ready beyond the free slots."""
RECORD_CODE_CHARS = 1500

ASYNC_POLL_SECONDS = 15.0
"""Pause between polls of the slotted loop when nothing ended or started."""

SYSTEM_PROMPT = (
    "You are HypoAgent, an ML research agent. You improve one component of a "
    "research codebase by stating falsifiable hypotheses, testing them, and "
    "keeping only changes whose benefit holds on every setting the task is "
    "scored on. Answer only by calling the tool you are given."
)

WRITE_TOOL: dict[str, Any] = {
    "name": "write_program",
    "description": "Return the complete program text that replaces the editable region(s).",
    "input_schema": {
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "The whole new program, every marker line included "
                "when it has several regions.",
            },
            "notes": {
                "type": "string",
                "description": "What changed and why, in a sentence or two.",
            },
        },
        "required": ["code"],
    },
}

FAMILIES_TOOL: dict[str, Any] = {
    "name": "list_families",
    "description": "List the distinct families of methods worth trying on this task.",
    "input_schema": {
        "type": "object",
        "properties": {
            "families": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "mechanism": {
                            "type": "string",
                            "description": "Why methods of this family could help here.",
                        },
                    },
                    "required": ["name", "mechanism"],
                },
            }
        },
        "required": ["families"],
    },
}

PROBE_PROPOSE_TOOL: dict[str, Any] = {
    "name": "propose_hypotheses",
    "description": "Propose hypotheses, each with its predicted effect on every visible setting.",
    "input_schema": {
        "type": "object",
        "properties": {
            "hypotheses": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "family": {
                            "type": "string",
                            "description": "One of the listed families, or a new one.",
                        },
                        "action": {
                            "type": "string",
                            "enum": ["propose", "refine", "combine"],
                        },
                        "parents": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Probed candidate ids it builds on (refine: one, combine: two).",
                        },
                        "rationale": {
                            "type": "string",
                            "description": "The mechanism, and why it should hold on the held-out settings too.",
                        },
                        "falsifier": {
                            "type": "string",
                            "description": "The probe outcome that would show the mechanism wrong.",
                        },
                        "predicted": {
                            "type": "object",
                            "description": "Per setting the brief names: predicted test accuracy minus "
                            "the best baseline's, in accuracy points.",
                            "additionalProperties": {"type": "number"},
                        },
                        "spread": {
                            "type": "number",
                            "description": "Standard deviation of your prediction, in accuracy points.",
                        },
                    },
                    "required": [
                        "title",
                        "family",
                        "rationale",
                        "falsifier",
                        "predicted",
                    ],
                },
            },
            "insight": {
                "type": "string",
                "description": "What the measurements so far say about this task.",
            },
        },
        "required": ["hypotheses"],
    },
}

PREDICT_TOOL: dict[str, Any] = {
    "name": "predict_outcome",
    "description": "Predict a written program's effect on every visible setting.",
    "input_schema": {
        "type": "object",
        "properties": {
            "reasoning": {
                "type": "string",
                "description": "How the program differs from the records and what that does.",
            },
            "predicted": PROBE_PROPOSE_TOOL["input_schema"]["properties"]["hypotheses"][
                "items"
            ]["properties"]["predicted"],
            "spread": PROBE_PROPOSE_TOOL["input_schema"]["properties"]["hypotheses"][
                "items"
            ]["properties"]["spread"],
        },
        "required": ["predicted"],
    },
}


class LLMError(RuntimeError):
    """The model gave no usable reply after every retry."""


@dataclass
class CallStats:
    calls: int = 0
    failures: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0


class ToolCaller:
    """One-tool requests through MLS-Bench's client.

    The client returns a tool call or ``None`` (a prose reply, or arguments it
    could not parse), so every structured reply the search needs is a tool call,
    and a bad one is re-asked in a fresh single-message request that names the
    problem: sending a rejected reply back is not something every client accepts.
    """

    def __init__(
        self,
        client: Any,
        *,
        log_path: Path | None = None,
        sleep: Callable[[float], None] = time.sleep,
        log_prompts: bool = False,
    ) -> None:
        self.client = client
        self.log_path = log_path
        self.sleep = sleep
        self.log_prompts = log_prompts
        """Whether each logged request also records its prompt."""
        self.stats = CallStats()

    def ask(
        self,
        prompt: str,
        tool: Mapping[str, Any],
        validate: Callable[[dict[str, Any]], str],
    ) -> dict[str, Any]:
        name = str(tool["name"])
        problem = ""
        for attempt in range(1, REPLY_ATTEMPTS + 1):
            content = prompt
            if problem:
                content += (
                    f"\n\nYour previous reply was rejected: {problem}. Reply only by "
                    f"calling `{name}` with arguments that follow its schema."
                )
            action = self._call(content, tool)
            reply = (
                action.get("input")
                if isinstance(action, dict) and action.get("name") == name
                else None
            )
            if isinstance(reply, dict):
                problem = validate(reply)
            else:
                problem = f"it made no `{name}` call"
            self._log(name, attempt, reply, problem, content)
            if isinstance(reply, dict) and not problem:
                return reply
        self.stats.failures += 1
        raise LLMError(
            f"no usable `{name}` reply in {REPLY_ATTEMPTS} attempts: {problem}"
        )

    def _call(self, content: str, tool: Mapping[str, Any]) -> Any:
        messages = [{"role": "user", "content": content}]
        pauses = list(CALL_RETRY_PAUSES)
        while True:
            started = time.monotonic()
            self.stats.calls += 1
            try:
                action = self.client.call(messages, [dict(tool)], SYSTEM_PROMPT)
            except Exception as exc:  # noqa: BLE001 - transport faults are retried, then reported
                self.stats.seconds += time.monotonic() - started
                if not pauses or getattr(exc, "retryable", True) is False:
                    raise LLMError(
                        f"model call failed: {type(exc).__name__}: {exc}"
                    ) from exc
                pause = pauses.pop(0)
                logger.warning(
                    "model call failed (%s: %s); retrying in %.0fs",
                    type(exc).__name__,
                    exc,
                    pause,
                )
                self.sleep(pause)
                continue
            self.stats.seconds += time.monotonic() - started
            usage = getattr(self.client, "_last_usage", None)
            if isinstance(usage, dict):
                self.stats.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                self.stats.completion_tokens += int(usage.get("completion_tokens") or 0)
            return action

    def _log(
        self, name: str, attempt: int, reply: Any, problem: str, prompt: str = ""
    ) -> None:
        if self.log_path is None:
            return
        record = {"tool": name, "attempt": attempt, "problem": problem, "reply": reply}
        if self.log_prompts:
            record["prompt"] = prompt
        with self.log_path.open("a") as sink:
            sink.write(json.dumps(record, default=str) + "\n")


def final_verdict(
    score: float | None, effects: Mapping[str, float], reference_total: float | None
) -> str:
    """The keep rule for the tested candidate, with the task's visible
    settings as its shards.

    With three or more settings an idea must clear a t-statistic of one across
    them, as the converge step requires across shards; with one or two there is
    no spread to test, so no setting may be worse.
    """
    if score is None or score <= FAIL_CLOSED_SCORE:
        return "dead"
    values = list(effects.values())
    if not values:
        better = reference_total is None or score > reference_total
        return "kept" if better else "dropped"
    mean = sum(values) / len(values)
    if mean <= 0:
        return "dropped"
    if len(values) < 3:
        return "kept" if min(values) >= 0 else "dropped"
    spread = statistics.stdev(values)
    if spread == 0 or mean / (spread / math.sqrt(len(values))) >= 1.0:
        return "kept"
    return "dropped"


def strip_fence(code: str) -> str:
    """The code inside a markdown fence the model wrapped it in, if any."""
    text = code.strip("\n")
    lines = text.splitlines()
    if (
        len(lines) >= 2
        and lines[0].lstrip().startswith("```")
        and lines[-1].strip() == "```"
    ):
        return "\n".join(lines[1:-1]) + "\n"
    return code if code.endswith("\n") else code + "\n"


def format_score(value: float | None) -> str:
    return "none" if value is None else f"{value:.4f}"


def _effects_text(effects: Mapping[str, float]) -> str:
    if not effects:
        return "none"
    return ", ".join(f"{name} {value:+.4f}" for name, value in effects.items())


def validate_code(reply: dict[str, Any]) -> str:
    return "" if str(reply.get("code") or "").strip() else "`code` is empty"


def validate_prediction(reply: dict[str, Any], settings: Sequence[str]) -> str:
    predicted = reply.get("predicted")
    if not isinstance(predicted, dict):
        return "`predicted` must map each visible setting to a number"
    missing = [s for s in settings if not isinstance(predicted.get(s), (int, float))]
    return f"no numeric prediction for {', '.join(missing)}" if missing else ""


def validate_families(reply: dict[str, Any]) -> str:
    families = reply.get("families")
    if not isinstance(families, list) or len(families) < 2:
        return "`families` must list at least two families"
    if not all(
        isinstance(f, dict) and str(f.get("name") or "").strip() for f in families
    ):
        return "every family needs a name"
    return ""


def validate_hypotheses(
    reply: dict[str, Any], settings: Sequence[str], probed: set[str]
) -> str:
    hypotheses = reply.get("hypotheses")
    if not isinstance(hypotheses, list) or not hypotheses:
        return "`hypotheses` must be a non-empty list"
    for n, h in enumerate(hypotheses, 1):
        if not isinstance(h, dict) or not str(h.get("title") or "").strip():
            return f"hypothesis {n} needs a title"
        predicted = h.get("predicted")
        if not isinstance(predicted, dict):
            return (
                f"hypothesis {n}: `predicted` must map each visible setting to a number"
            )
        missing = [
            s for s in settings if not isinstance(predicted.get(s), (int, float))
        ]
        if missing:
            return f"hypothesis {n}: no numeric prediction for {', '.join(missing)}"
        action = h.get("action") or "propose"
        parents = [str(p) for p in h.get("parents") or []]
        need = {"refine": 1, "combine": 2}.get(str(action), 0)
        if need and (len(set(parents)) != need or not set(parents) <= probed):
            return f"hypothesis {n}: {action} needs {need} probed candidate id(s) as parents"
    return ""


Draft = tuple[str | None, str, str]
"""(program or None, last error, notes) of a written hypothesis (``draft``)."""
Refined = tuple[Draft | None, dict[str, Any] | None]
"""(the program drafted if there was none, the re-prediction) (``refine_request``)."""


class ProbeSearch(MemoryMixin, VerificationMixin, MeasurementMixin):
    """The search: quantitative hypotheses decide where a fixed GPU budget of
    full-fidelity runs goes, and the one test goes to a confirmed candidate.

    A probe runs a candidate on one setting exactly as the full test does (all its
    data, its whole schedule) and is compared with the baseline table's accuracy
    there; no reference arm is run. Every hypothesis states beforehand, in accuracy
    points, what it will do on each setting. Those predictions, calibrated online
    against the probes already measured, are the prior of a per-setting posterior
    (§4.3). The posterior decides which candidates get their next run, which measured
    candidates are re-run at a fresh seed (§4.4), what the LLM is shown, and which
    candidate takes the test (§4.5).
    """

    def __init__(
        self,
        *,
        caller: ToolCaller,
        evaluator: SlotEvaluator,
        scoring: ScoreSpecBundle,
        reference: Reference,
        context: TaskContext,
        settings: RepriseSettings,
        lab: CellLab,
        baselines: Mapping[str, Mapping[str, Any]],
        full_scoring: ScoreSpecBundle,
        evidence_params: Params | str,
        state_path: Path | None = None,
    ) -> None:
        self.caller = caller
        self.evaluator = evaluator
        self.scoring = scoring
        self.reference = reference
        self.context = context
        self.settings = settings
        self.state_path = state_path
        self.lab = lab
        self.ideas = []
        self.insight = ""
        """What the LLM last said the measurements show about the task."""
        self.exhausted = False
        self.waves: list[dict[str, Any]] = []
        self._next_id = 0
        self.finishing = False
        self.final = {}
        self.full_scoring = full_scoring
        self.noise_by_setting = dict(settings.probe_noise_by_setting)
        self.held_out = []
        self.held_out_runs = []
        self.noise = settings.probe_noise
        self.families: list[dict[str, str]] = []
        self.rng = random.Random(0)
        names = list(self.context.settings)
        names += [
            str(s)
            for s in getattr(full_scoring.spec, "settings", {}) or {}
            if str(s) not in names
        ]
        rows = {name: numeric_columns(dict(row)) for name, row in baselines.items()}
        self.seed_means = bool(baselines) and all(
            str(row.get("seed")) == "mean" for row in baselines.values()
        )
        """Whether every baseline row is a mean over seeds."""
        self.metric = {}
        for s in names:
            columns = {c for row in rows.values() for c in row if c.endswith(f"_{s}")}
            self.metric[s] = next(
                (c for c in sorted(columns) if c.startswith("test_acc")),
                min(columns, default=f"test_acc_{s}"),
            )
        self.table = {
            name: {
                s: float(row[self.metric[s]]) for s in names if self.metric[s] in row
            }
            for name, row in rows.items()
        }
        self.best = {}
        self.floor = {}
        for s in names:
            values = [v[s] for v in self.table.values() if s in v]
            if values:
                self.best[s], self.floor[s] = max(values), min(values)
        self.visible = [s for s in self.context.settings if s in self.best]
        self.reference_score = 0.0
        self.verify_spent = 0.0
        self.collapse_effect = COLLAPSE_EFFECT
        self.top_verifications = 0
        self.slots = max(0, settings.probe_slots)
        self.llm_workers = max(1, settings.llm_workers)
        self.inflight = []
        self.busy = set()
        self.idle_rounds = 0
        self.slot_seconds = 0.0
        self.loop_seconds = 0.0
        self.sleep: Callable[[float], None] = time.sleep
        self._siblings = {}
        self.live = None
        self.evidence = (
            evidence_params
            if isinstance(evidence_params, Params)
            else hand_params(
                {s: self.noise_for(s) for s in self.best},
                {s: (0.0, PRIOR_SPREAD) for s in self.best},
            )
        )

    def record_wave(self, wave: Sequence[Idea], mode: str) -> None:
        if not wave:
            return
        number = len(self.waves) + 1
        self.waves.append(
            {"wave": number, "mode": mode, "ideas": [i.idea_id for i in wave]}
        )
        for idea in wave:
            idea.wave = number

    def derived(self, action: str, parents: Sequence[Idea], **fields: str) -> Idea:
        names = " + ".join(p.title for p in parents)
        default = f"Merge of {names}" if action == "merge" else f"Refinement of {names}"
        idea = self.new_idea(
            {**fields, "title": fields.get("title") or default},
            action=action,
            parents=[p.idea_id for p in parents],
        )
        self.ideas.append(idea)
        return idea

    def set_visible(self) -> None:
        """The settings probes can run: the scored ones the lab has a cell for; the
        held-out settings the baseline table covers, and those of them the lab has a
        cell for too (``probe_held_out_runs``); and the strongest baseline's score over
        all of them."""
        units = self.lab.unit_map()
        self.visible = [s for s in self.visible if s in units]
        self.held_out = [s for s in self.best if s not in self.visible]
        self.held_out_runs = [s for s in self.held_out if s in units]
        self.reference_score = max(
            (
                self.task_score({s: v[s] - self.best[s] for s in self.scored})
                for v in self.table.values()
                if all(s in v for s in self.scored)
            ),
            default=0.0,
        )

    def add_baseline(self) -> Idea | None:
        """The strongest baseline as a candidate, measured like one but never
        submitted, once."""
        if any(i.idea_id == BASELINE_IDEA for i in self.ideas):
            return None
        baseline = self.new_idea(
            {
                "title": f"strongest baseline ({self.lab.reference_source})",
                "rationale": "the strongest baseline as it runs here",
            }
        )
        baseline.idea_id = BASELINE_IDEA
        baseline.family = "baseline"
        baseline.code = reference_code(
            self.lab.plan, self.lab.base_texts, self.lab.reference_texts
        )
        self.ideas.append(baseline)
        return baseline

    def run(self) -> None:
        """Up to ``slots`` probes run at once. Whenever one ends, its result enters the
        evidence and the freed slot goes to the most valuable next run: a written
        candidate's next setting, or a fresh-seed verification (§4.4), whose priority
        check (the reserved top entry) goes ahead of any probe. Model requests
        (proposals, programs, refined predictions) run on worker threads beside the
        probes: they read the search and return replies (``draft``,
        ``refine_request``, the proposal), and ideas and measurements change on this
        thread alone. An idea with a request out is ``busy``: never scheduled."""
        if not self.lab.units:
            self.lab.setup()
        self.set_visible()
        baseline = self.add_baseline()
        if not self.families:
            self.discover_families()
        self.save()
        if baseline is not None:
            self.launch("probe", baseline, list(self.tested), self.lab.seed, 0.0)
        started_at = time.monotonic()
        with ThreadPoolExecutor(max_workers=self.llm_workers) as pool:
            tasks: dict[Future[Any], tuple[str, list[Idea]]] = {}
            while not self.exhausted:
                changed = self.collect_cells() + self.collect_tasks(pool, tasks)
                self.request_work(pool, tasks)
                started = self.fill_slots()
                # Saved before the loop can end: the choice and final test that follow
                # run for hours without a save.
                if changed or started:
                    self.save()
                if not (self.inflight or tasks or started):
                    break
                if not (changed or started):
                    self.sleep(ASYNC_POLL_SECONDS)
        self.loop_seconds = time.monotonic() - started_at
        self.finish()
        self.save()

    def collect_cells(self) -> int:
        """Record every running probe that has ended; how many there were."""
        done = [f for f in self.inflight if self.lab.done(f.handle)]
        for f in done:
            self.inflight.remove(f)
            result = self.lab.finish("probe", f.handle, f.idea.idea_id)
            self.slot_seconds += result.seconds
            self.record_probe(f.idea, f.setting, f.gain, *f.prior, f.handle.job, result)
            if f.kind == "verify":
                self.verify_spent += result.seconds * f.handle.job.unit.compute
                for c in f.idea.cells:
                    if c["setting"] == f.setting and int(c["seed"]) == f.seed:
                        c["verify"] = True
        return len(done)

    def collect_tasks(
        self, pool: ThreadPoolExecutor, tasks: dict[Future[Any], tuple[str, list[Idea]]]
    ) -> int:
        """Apply every model request that has returned; how many there were."""
        finished = [t for t in tasks if t.done()]
        for fut in finished:
            kind, ideas = tasks.pop(fut)
            for idea in ideas:
                self.busy.discard(idea.idea_id)
            try:
                reply = fut.result()
            except LLMError as exc:
                logger.warning("%s request failed: %s", kind, exc)
                reply = None
            if kind == "write":
                self.apply_draft(ideas[0], cast(Draft, reply))
            elif kind == "refine":
                self.apply_refined(ideas[0], *cast(Refined, reply))
            else:
                self.after_proposal(pool, tasks, reply)
        return len(finished)

    def after_proposal(
        self,
        pool: ThreadPoolExecutor,
        tasks: dict[Future[Any], tuple[str, list[Idea]]],
        reply: Mapping[str, Any] | None,
    ) -> None:
        made = self.apply_proposal(reply) if reply else []
        cal = self.calibration()
        best = self.incumbent(cal)
        worth = any(self.expected_gain(i, cal, best) > MIN_IMPROVEMENT for i in made)
        self.idle_rounds = 0 if worth else self.idle_rounds + 1
        for idea in self.refine_candidates(made):
            self.busy.add(idea.idea_id)
            tasks[pool.submit(self.refine_request, idea)] = ("refine", [idea])

    def request_work(
        self, pool: ThreadPoolExecutor, tasks: dict[Future[Any], tuple[str, list[Idea]]]
    ) -> None:
        """Keep ``READY_MARGIN`` more written candidates than free slots: write the
        most promising unwritten hypotheses, and ask for new ones when those run out,
        while the budget can still finish a candidate."""
        free = max(self.slots - len(self.inflight), 0)
        writing = sum(kind == "write" for kind, _ in tasks.values())
        want = free + READY_MARGIN - len(self.probe_options(True)) - writing
        for idea in self.unwritten_by_value()[: max(want, 0)]:
            self.busy.add(idea.idea_id)
            tasks[pool.submit(self.draft, idea)] = ("write", [idea])
            want -= 1
        proposing = any(kind in ("propose", "refine") for kind, _ in tasks.values())
        if (
            want > 0
            and not proposing
            and self.idle_rounds < MAX_UNTESTED_IN_A_ROW
            and self.probe_left() >= self.cheapest_finish()
        ):
            prompt, check = self.propose_request()
            tasks[pool.submit(self.caller.ask, prompt, PROBE_PROPOSE_TOOL, check)] = (
                "propose",
                [],
            )

    def unwritten_by_value(self) -> list[Idea]:
        """Hypotheses without a program and worth a probe, most promising first."""
        cal = self.calibration()
        best = self.incumbent(cal)
        scored = [
            (self.expected_gain(i, cal, best), i)
            for i in self.alive_candidates()
            if not i.code and i.idea_id not in self.busy
        ]
        return [
            i for g, i in sorted(scored, key=lambda x: -x[0]) if g > MIN_IMPROVEMENT
        ]

    def fill_slots(self) -> int:
        """Start the most valuable runs while slots are free; how many started."""
        started = 0
        while len(self.inflight) < self.slots:
            action = self.next_action()
            if action is None or not self.launch(*action):
                break
            started += 1
            if action[0] == "probe":
                self.idle_rounds = 0
        return started

    def launch(
        self, kind: str, idea: Idea, settings: Sequence[str], seed: int, gain: float
    ) -> int:
        """Start ``idea`` on each setting at ``seed``; a twin's run there is copied
        instead. How many settings it covered."""
        cal = self.calibration()
        covered = 0
        for setting in settings:
            twin = self.twin_probe(idea, setting, seed)
            if twin is not None:
                copied = {
                    **twin,
                    "predicted": idea.predicted.get(setting),
                    "copied": True,
                    **self.own_surprise(idea, setting, twin, cal),
                }
                idea.cells.append(
                    {**copied, "verify": True} if kind == "verify" else copied
                )
                self.after_probe(idea)
                covered += 1
                continue
            shard = next(
                s.shard_id
                for s in self.lab.shards
                if s.shard_id.startswith(f"{setting}@")
            )
            job = self.lab.job(
                f"{idea.idea_id}-probe-{setting}-s{seed}",
                Cell(shard, setting),
                self.texts(idea),
                seed,
            )
            self.inflight.append(
                InFlight(
                    self.lab.start(job),
                    idea,
                    setting,
                    seed,
                    kind,
                    gain,
                    self.prior(idea, setting, cal),
                    self.probe_cost(setting),
                )
            )
            covered += 1
        print(
            f"[reprise] {kind} {idea.idea_id} on {', '.join(settings)} at seed "
            f"{seed}; {len(self.inflight)} of {self.slots} slots busy",
            flush=True,
        )
        return covered

    def discover_families(self) -> None:
        prompt = "\n\n".join(
            [
                self.task_block(),
                "# Current program\n\n" + fenced(self.context.program),
                self.baseline_block(),
                "List the distinct families of methods worth trying on this task, "
                "between 5 and 10: the families the baselines belong to, and the others "
                "the literature on this problem would point to. Name each by its "
                "mechanism, not by one paper.",
            ]
        )
        try:
            reply = self.caller.ask(prompt, FAMILIES_TOOL, validate_families)
        except LLMError as exc:
            logger.warning("list_families failed: %s", exc)
            return
        self.families = [
            {"name": str(f["name"]).strip(), "mechanism": str(f.get("mechanism") or "")}
            for f in reply["families"]
        ]

    def propose_request(self) -> tuple[str, Callable[[dict[str, Any]], str]]:
        """The proposal prompt and the check its reply must pass, from the state now."""
        probed = {i.idea_id for i in self.ideas if i.cells and i.code}
        parents = self.refine_parents()
        prompt = "\n\n".join(
            block
            for block in [
                self.task_block(),
                "# Current program\n\n" + fenced(self.context.program),
                self.baseline_block(),
                self.ledger_block(),
                self.evidence_display_block(),
                self.refine_block(parents),
                self.calibration_block(),
                self.propose_brief(),
            ]
            if block
        )
        ids = {i.idea_id for i in parents}
        return prompt, lambda r: validate_hypotheses(
            r, self.scored, probed
        ) or refine_quota_problem(r, ids, self.refine_quota(parents))

    def apply_proposal(self, reply: Mapping[str, Any]) -> list[Idea]:
        """Add a proposal reply's new hypotheses to the search."""
        self.insight = str(reply.get("insight") or self.insight)
        known = {i.idea_id: i for i in self.ideas}
        titles = {i.title.strip().lower() for i in self.ideas}
        made = []
        for h in reply["hypotheses"][:PROBE_BATCH]:
            if str(h["title"]).strip().lower() in titles:
                continue
            titles.add(str(h["title"]).strip().lower())
            action = {"refine": "update", "combine": "merge"}.get(
                str(h.get("action") or "propose"), "propose"
            )
            parents = [
                known[p] for p in dict.fromkeys(h.get("parents") or []) if p in known
            ]
            fields = {
                "title": str(h["title"]),
                "rationale": str(h.get("rationale") or ""),
                "falsifier": str(h.get("falsifier") or ""),
                "expected": ", ".join(
                    f"{s}: {float(h['predicted'][s]):+.2f}" for s in self.scored
                ),
            }
            idea = (
                self.derived(action, parents, **fields)
                if action != "propose" and parents
                else self.new_idea(fields)
            )
            if all(idea is not known_idea for known_idea in self.ideas):
                self.ideas.append(idea)
            idea.family = str(h.get("family") or "").strip()
            idea.predicted = {s: float(h["predicted"][s]) for s in self.scored}
            spread = h.get("spread")
            idea.spread = float(spread) if isinstance(spread, (int, float)) else None
            made.append(idea)
        self.record_wave(made, "propose")
        print(
            f"[reprise] proposed {len(made)}: "
            + "; ".join(
                f"{i.idea_id} {i.title!r} [{i.family}] {i.expected}" for i in made
            ),
            flush=True,
        )
        return made

    def probe(
        self, chosen: Sequence[tuple[Idea, str, float]], seed: int | None = None
    ) -> int:
        """Write each chosen candidate that has no program yet, then run every
        probe at once (at the task's seed unless ``seed``); returns how many
        were measured."""
        seed = self.lab.seed if seed is None else seed
        cal = self.calibration()
        pending: list[tuple[Idea, str, float, float, float, CellJob]] = []
        ran = 0
        for idea, setting, gain in chosen:
            if not idea.code and not self.write(idea):
                continue
            prior_mean, prior_sd = self.prior(idea, setting, cal)
            twin = self.twin_probe(idea, setting, seed)
            if twin is not None:
                # The same program was already run there: reuse it, spend nothing.
                idea.cells.append(
                    {
                        **twin,
                        "predicted": idea.predicted.get(setting),
                        "copied": True,
                        **self.own_surprise(idea, setting, twin, cal),
                    }
                )
                self.after_probe(idea)
                ran += 1
                continue
            shard = next(
                s.shard_id
                for s in self.lab.shards
                if s.shard_id.startswith(f"{setting}@")
            )
            job = self.lab.job(
                f"{idea.idea_id}-probe-{setting}-s{seed}",
                Cell(shard, setting),
                self.texts(idea),
                seed,
            )
            pending.append((idea, setting, gain, prior_mean, prior_sd, job))
        if not pending:
            return ran
        results = self.lab.run(
            "probe", [p[5] for p in pending], ",".join(p[0].idea_id for p in pending)
        )
        for (idea, setting, gain, prior_mean, prior_sd, job), result in zip(
            pending, results
        ):
            self.record_probe(idea, setting, gain, prior_mean, prior_sd, job, result)
            ran += 1
        return ran

    def own_surprise(
        self, idea: Idea, setting: str, twin: Mapping[str, Any], cal: Calibration
    ) -> dict[str, float]:
        """The prior and surprise of a run copied from a layout twin, against
        ``idea``'s own prior as ``record_probe`` computes them."""
        prior_mean, prior_sd = self.prior(idea, setting, cal)
        effect = float(twin["effect"])
        surprise = (effect - prior_mean) / math.hypot(prior_sd, self.noise_for(setting))
        return {"prior": round(prior_mean, 3), "surprise": round(surprise, 2)}

    def record_probe(
        self,
        idea: Idea,
        setting: str,
        gain: float,
        prior_mean: float,
        prior_sd: float,
        job: CellJob,
        result: CellResult,
    ) -> None:
        alive = not result.dead and result.accuracy is not None
        effect = (
            float(cast(float, result.accuracy)) - self.best[setting]
            if alive
            else DEAD_EFFECT
        )
        surprise = (effect - prior_mean) / math.hypot(prior_sd, self.noise_for(setting))
        idea.cells.append(
            {
                "shard_id": job.shard.shard_id,
                "setting": setting,
                "seed": job.seed,
                "predicted": idea.predicted.get(setting),
                "prior": round(prior_mean, 3),
                "accuracy": result.accuracy,
                "effect": round(effect, 3),
                "alive": alive,
                "surprise": round(surprise, 2),
                "expected_gain": round(gain, 5),
                "stop": result.stop,
                "gpu_seconds": round(result.seconds * job.unit.compute, 1),
                "output": "" if alive else result.output[-600:],
            }
        )
        if not alive:
            idea.feedback = feedback_digest(result.output, 800)
        self.after_probe(idea)
        self.refresh_online()
        print(
            f"[reprise] probe {idea.idea_id} {idea.title!r} on {setting}: "
            f"acc {result.accuracy} effect {effect:+.2f} (predicted "
            f"{idea.predicted.get(setting)}, prior {prior_mean:+.2f}), {idea.status}; "
            f"GPU {self.lab.ledger.total:.0f}s of {self.settings.gpu_budget_seconds:.0f}s",
            flush=True,
        )

    def twin_probe(self, idea: Idea, setting: str, seed: int) -> dict[str, Any] | None:
        code = " ".join(idea.code.split())
        for other in self.ideas:
            if other is idea or " ".join(other.code.split()) != code:
                continue
            for c in other.cells:
                same_seed = int(c.get("seed", self.lab.seed)) == seed
                if c["setting"] == setting and same_seed and not c.get("copied"):
                    return dict(c)
        return None

    def texts(self, idea: Idea) -> dict[str, str]:
        return program_texts(self.lab.plan, self.lab.base_texts, idea.code)

    def refine_candidates(self, made: Sequence[Idea]) -> list[Idea]:
        """The proposal's most promising hypotheses, written and predicted again from
        similar measured programs (``refine_request``)."""
        cal = self.calibration()
        best_value = self.incumbent(cal)
        return sorted(made, key=lambda i: -self.expected_gain(i, cal, best_value))[
            :REPREDICTIONS
        ]

    def refine_request(self, idea: Idea) -> Refined:
        """(the program drafted if ``idea`` had none, the refined prediction reply);
        reads the state only, so a worker thread can run it."""
        drafted = None if idea.code else self.draft(idea)
        code = idea.code or (drafted[0] if drafted else None)
        if not code:
            return drafted, None
        return drafted, self.predict_from_records(idea, code)

    def apply_refined(
        self,
        idea: Idea,
        drafted: Draft | None,
        reply: Mapping[str, Any] | None,
    ) -> None:
        if drafted is not None and not self.apply_draft(idea, drafted):
            return
        if reply is None:
            return
        idea.predicted_blind = dict(idea.predicted)
        idea.predicted = {s: float(reply["predicted"][s]) for s in self.scored}
        spread = reply.get("spread")
        if isinstance(spread, (int, float)):
            idea.spread = float(spread)
        idea.expected = ", ".join(f"{s}: {idea.predicted[s]:+.2f}" for s in self.scored)
        print(
            f"[reprise] refined {idea.idea_id}: {idea.predicted_blind} -> "
            f"{idea.predicted}",
            flush=True,
        )

    def predict_from_records(self, idea: Idea, code: str = "") -> dict[str, Any] | None:
        records = self.similar_records(idea, code)
        shown = []
        for n, r in enumerate(records, 1):
            text = str(r.get("code") or "")
            if len(text) > RECORD_CODE_CHARS:
                text = text[:RECORD_CODE_CHARS] + "\n... [truncated]"
            measured = self.measured_text(r)
            shown.append(
                f"## Record {n}: {r.get('title') or '-'}\nMeasured test accuracy: "
                f"{measured or 'none'}\n\n" + fenced(text)
            )
        prompt = "\n\n".join(
            [
                self.task_block(),
                self.baseline_block(),
                self.hypothesis_block(idea),
                "# The program to predict\n\n" + fenced(code or idea.code),
                "# Similar programs and what they measured\n\n"
                + ("\n\n".join(shown) or "None yet."),
                "Predict, for every setting ("
                + self.settings_named()
                + "), this program's test accuracy minus the best baseline's, in "
                "accuracy points, with `spread` its standard deviation. What similar "
                "code measured is usually a better guide than the hypothesis: say how "
                "this program differs from the closest records and what that changes.",
            ]
        )
        try:
            return self.caller.ask(
                prompt, PREDICT_TOOL, lambda r: validate_prediction(r, self.scored)
            )
        except LLMError as exc:
            logger.warning("predict_outcome failed for %s: %s", idea.idea_id, exc)
            return None

    def implement_reply(self, idea: Idea, error: str) -> tuple[str, str] | None:
        """(program, notes) the model writes for ``idea``; reads the state only."""
        parts = [self.task_block(), self.hypothesis_block(idea)]
        parents = [i for i in self.ideas if i.idea_id in idea.parents]
        for parent in parents:
            parts.append(
                f"# Program of {parent.idea_id} ({parent.title}): "
                f"{self.parent_results(parent)}\n\n"
                + fenced(parent.code)
                + (
                    "\n\nIts test output ended with:\n\n" + fenced(parent.feedback)
                    if parent.feedback
                    else ""
                )
            )
        if not parents:
            parts.append("# Current program\n\n" + fenced(self.context.program))
        if error:
            parts.append(
                "# Your previous attempt was rejected before testing\n\n" + error
            )
        if self.context.multi_region:
            parts.append(
                "Write the complete new program: every region, each directly below "
                "its marker line kept exactly as given, in order. Each region "
                "replaces its original lines verbatim, so keep indentation and "
                "surrounding names valid there. Put only code in `code`."
            )
        else:
            parts.append(
                "Write the complete new program: it replaces the editable region "
                "verbatim, so keep indentation and surrounding names valid there. "
                "Put only code in `code`."
            )
        try:
            reply = self.caller.ask("\n\n".join(parts), WRITE_TOOL, validate_code)
        except LLMError as exc:
            logger.error("could not implement %s: %s", idea.idea_id, exc)
            return None
        return strip_fence(str(reply["code"])), str(reply.get("notes") or "")

    def implement(self, idea: Idea, error: str) -> str | None:
        written = self.implement_reply(idea, error)
        if written is None:
            return None
        idea.notes = written[1]
        return written[0]

    def write(self, idea: Idea) -> bool:
        """Have ``idea`` written, rewriting it with the error while it does not parse."""
        return self.apply_draft(idea, self.draft(idea))

    def draft(self, idea: Idea) -> Draft:
        """(program or None, last error, notes) for ``idea``, rewritten with the error
        while it does not parse; reads the state only, so a worker thread can run it."""
        error, notes = "", ""
        for _ in range(REPAIRS + 1):
            written = self.implement_reply(idea, error)
            if written is None:
                break
            code, notes = written
            error = self.lab.check_program(code)
            if not error:
                return code, "", notes
        return None, error, notes

    def apply_draft(self, idea: Idea, drafted: Draft) -> bool:
        code, error, notes = drafted
        idea.notes = notes or idea.notes
        if code is not None:
            idea.code = code
            return True
        idea.status = "rejected"
        idea.feedback = error
        return False

    def measure(self, idea: Idea, code: str | None) -> None:
        """Test ``code``, already written for ``idea``; a candidate MLS-Bench
        rejects before testing is rewritten with the error."""
        tools = self.evaluator.tools
        error = ""
        for attempt in range(REPAIRS + 1):
            if attempt:
                code = self.implement(idea, error)
            if code is None:
                break
            idea.code = code
            before = int(tools.test_count)
            outcome = self.evaluator.evaluate(code, idea.idea_id)
            if int(tools.test_count) != before:
                self.record(idea, outcome)
                return
            if not outcome.failed:
                # Declined for the run's sake: no test left, no time for one,
                # the run stopping, or the last test held for the baseline.
                idea.feedback = outcome.feedback
                self.exhausted = True
                return
            error = outcome.feedback
            logger.info("%s rejected before testing: %s", idea.idea_id, error[:200])
        idea.status = "rejected"
        idea.feedback = error

    def record(self, idea: Idea, outcome: Any) -> None:
        metrics = {
            key: float(value)
            for key, value in outcome.metrics.items()
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
            and key not in ("combined_score", "_had_failures")
        }
        score = float(outcome.metrics.get("combined_score", FAIL_CLOSED_SCORE))
        idea.test_index = int(self.evaluator.tools.test_count)
        idea.score = score if score > FAIL_CLOSED_SCORE else None
        idea.feedback = feedback_digest(str(outcome.feedback), FEEDBACK_CHARS)
        if idea.score is not None and self.reference.settings:
            own = setting_scores(self.scoring, metrics)
            idea.effects = {
                name: value - self.reference.settings[name]
                for name, value in own.items()
                if name in self.reference.settings
            }
        idea.status = final_verdict(idea.score, idea.effects, self.reference.total)
        first_line = str(outcome.feedback).strip().splitlines()[:1]
        print(
            f"[reprise] {first_line[0] if first_line else 'test'} -> "
            f"{idea.idea_id} ({idea.action}) {idea.title!r}: score "
            f"{format_score(idea.score)}, effects {_effects_text(idea.effects)}: {idea.status}",
            flush=True,
        )
        tools = self.evaluator.tools
        self.lab.ledger.add(
            "test",
            test_gpu_seconds(
                outcome.metrics,
                getattr(tools, "test_cmd_entries", None) or [],
                len(getattr(tools, "seeds", None) or [0]),
            ),
            idea=idea.idea_id,
        )

    def finish(self) -> None:
        """Give the one test to the candidate ``final_pick`` takes."""
        if self.exhausted or not self.evaluator.can_evaluate_more():
            return
        self.finishing = True
        final, code = self.final_pick()
        self.record_wave([final], "final")
        self.measure(final, code)

    def task_block(self) -> str:
        blocks = [self.context.description.rstrip()]
        if self.context.surroundings:
            blocks.append(
                "# Read-only context around the program\n\n"
                + fenced(self.context.surroundings)
            )
        blocks.append(self.settings_block())
        if self.insight:
            blocks.append("# What the evidence says so far\n\n" + self.insight)
        return "\n\n".join(blocks)

    def hypothesis_block(self, idea: Idea) -> str:
        how = idea.action + (f" of {', '.join(idea.parents)}" if idea.parents else "")
        return (
            f"# Hypothesis to implement: {idea.idea_id} ({how})\n\n"
            f"Title: {idea.title}\nRationale: {idea.rationale or '-'}\n"
            f"Falsifier: {idea.falsifier or '-'}\nExpected: {idea.expected or '-'}"
        )

    def baseline_block(self) -> str:
        header = (
            "| baseline | "
            + " | ".join([*self.visible, *(f"{s} (held out)" for s in self.held_out)])
            + " |"
        )
        rule = "|---|" + "---|" * len(self.scored)
        rows = [
            f"| {name} | "
            + " | ".join(f"{v[s]:.2f}" if s in v else "-" for s in self.scored)
            + " |"
            for name, v in sorted(self.table.items())
        ]
        measure = (
            "mean test accuracy over seeds"
            if self.seed_means
            else "test accuracy, seed 42"
        )
        return "\n".join(
            [
                f"# Baselines ({measure}) and how the score reads them",
                "",
                header,
                rule,
                *rows,
                "",
                "On each setting the worst baseline scores 0 and the best 0.5; above the "
                "best the score keeps rising toward 1, below the worst it is floored "
                "near 0. The task's score is the geometric mean over every setting, "
                "held-out ones included, so one setting below its worst baseline "
                "collapses the whole score. Visible settings: best "
                + ", ".join(f"{s} {self.best[s]:.2f}" for s in self.visible)
                + "; worst "
                + ", ".join(f"{s} {self.floor[s]:.2f}" for s in self.visible)
                + "."
                + self.held_out_text(),
            ]
        )

    def held_out_text(self) -> str:
        if self.held_out_runs:
            return (
                " A held-out setting is run only after a candidate has every visible "
                "one, as the test runs it with them; its accuracy is then shown like "
                "theirs."
            )
        if self.held_out:
            return (
                " No probe can run a held-out setting: only your prediction "
                "speaks for it until the final test."
            )
        return ""

    def ledger_block(self) -> str:
        if not self.families and not any(i.family for i in self.ideas):
            return ""
        names = [f["name"] for f in self.families]
        names += sorted({i.family for i in self.ideas if i.family} - set(names))
        lines = ["# Method families and what probes have shown of each", ""]
        for name in names:
            mine = [i for i in self.ideas if i.family == name and i.cells]
            mechanism = next(
                (f["mechanism"] for f in self.families if f["name"] == name), ""
            )
            if not mine:
                lines.append(f"- {name}: not probed yet. {mechanism}")
                continue
            effects = [
                float(c["effect"]) for i in mine for c in i.cells if c.get("alive")
            ]
            best = f"best probe {max(effects):+.2f}" if effects else "every probe died"
            falsified = sum(i.status == "falsified" for i in mine)
            lines.append(
                f"- {name}: {len(mine)} candidate(s) probed, {best}"
                + (f", {falsified} falsified" if falsified else "")
                + "."
            )
        return "\n".join(lines)

    def calibration_block(self) -> str:
        cal = self.calibration()
        if not cal.pairs:
            return ""
        pairs = self.calibration_pairs()
        mp = statistics.mean(p for p, _ in pairs)
        mo = statistics.mean(o for _, o in pairs)
        return (
            "# How your predictions have done\n\n"
            f"Over {len(pairs)} probe(s) you predicted {mp:+.2f} on average and "
            f"{mo:+.2f} was measured; measured is about {cal.bias:+.2f} + "
            f"{cal.slope:.2f} x predicted, give or take {cal.spread:.2f}. Probes are "
            f"noisy by about {self.noise_text()}. Predict what you expect to be measured."
        )

    def noise_text(self) -> str:
        if not self.noise_by_setting:
            return f"{self.noise:.2f}"
        return ", ".join(f"{self.noise_for(s):.2f} on {s}" for s in self.visible)

    def propose_brief(self) -> str:
        """What to write next, with the rule that some hypotheses come from families
        not probed yet."""
        left = max(self.probe_left(), 0.0)
        costs = ", ".join(f"{s} ~{self.probe_cost(s):.0f}" for s in self.tested)
        runs = "one visible setting" if not self.held_out_runs else "one setting"
        untried = [
            f["name"]
            for f in self.families
            if not any(i.family == f["name"] and i.cells for i in self.ideas)
        ]
        new_families = 1 if self.refine_parents() else max(1, PROBE_BATCH // 3)
        whom = "them"
        head = (
            f"Propose {PROBE_BATCH} hypotheses: new ones (`propose`), or built "
            "on probed candidates (`refine` one, `combine` two that did well on "
            "different settings)."
        )
        coverage = (
            f" At least {new_families} of {whom} must come from families not "
            f"probed yet ({', '.join(untried)})."
            if untried and new_families > 0
            else ""
        )
        return (
            f"# Next\n\n{head} For each give its family, its mechanism and why it "
            "should hold on the held-out settings, a falsifier, and `predicted`: for "
            f"every setting ({self.settings_named()}), the test accuracy you "
            "expect minus the best baseline's, in accuracy points, with `spread` its "
            "standard deviation. Only some will be run: the predictions decide which, "
            "so make them honest rather than hopeful."
            + coverage
            + f" A probe runs {runs} "
            f"in full (GPU-seconds: {costs}); about {left:.0f} "
            "GPU-seconds are left for probes before the final candidate's full test, "
            "which also runs the held-out settings."
        )

    def settings_named(self) -> str:
        return ", ".join([*self.visible, *(f"{s} (held out)" for s in self.held_out)])

    def settings_block(self) -> str:
        return (
            "# Settings\n\nThe score is a geometric mean over settings, some of them "
            "held out from you, so a change has to help on all of them. Visible "
            f"settings: {', '.join(self.visible)}. Each hypothesis is run on the visible "
            "settings one at a time, exactly as the full test runs them; "
            + (
                "once it has all of them it is run on the held-out settings too."
                if self.held_out_runs
                else "only the final candidate is tested on the held-out settings."
            )
        )

    def summary(self) -> list[dict[str, Any]]:
        return [
            {k: v for k, v in asdict(idea).items() if k != "code"}
            for idea in self.ideas
        ]

    def state(self) -> dict[str, Any]:
        cal = self.calibration()
        return {
            "reference": asdict(self.reference),
            "insight": self.insight,
            "waves": self.waves,
            "ideas": [asdict(idea) for idea in self.ideas],
            "search": {**self.lab.state(), "final": self.final},
            "probe": {
                "families": self.families,
                "calibration": cal.__dict__,
                "noise": self.noise,
                "noise_by_setting": self.noise_by_setting,
                "best": self.best,
                "floor": self.floor,
                "reference_score": self.reference_score,
                "evidence": {
                    "params": params_to_json(self.evidence),
                    "verify_spent": round(self.verify_spent, 1),
                    "top_verifications": self.top_verifications,
                },
            },
        }

    def save(self) -> None:
        if self.state_path is None:
            return
        self.state_path.write_text(
            json.dumps(self.state(), indent=2, default=str) + "\n"
        )

    def search_summary(self) -> dict[str, Any]:
        """The run's GPU ledger, its final choice and what it believes at the end."""
        cal = self.calibration()
        return {
            "gpu_budget_seconds": self.settings.gpu_budget_seconds,
            "reference": self.lab.reference_source,
            "gpu_seconds": round(self.lab.ledger.total, 1),
            "gpu_seconds_by_kind": self.lab.ledger.by_kind(),
            "ledger": self.lab.ledger.entries,
            "final": self.final,
            "probe": {
                "calibration": cal.__dict__,
                "families": self.families,
                "probes": sum(len(i.cells) for i in self.ideas),
                "candidates_probed": sum(1 for i in self.ideas if i.cells),
                "hypotheses": len(self.ideas),
                "falsified": sum(i.status == "falsified" for i in self.ideas),
                "reference_score": round(self.reference_score, 4),
                "trajectory": [
                    {
                        "idea": i.idea_id,
                        "title": i.title,
                        "family": i.family,
                        "action": i.action,
                        "parents": i.parents,
                        "wave": i.wave,
                        "predicted": i.predicted,
                        "measured": {c["setting"]: c["effect"] for c in i.cells},
                        "posterior_score": round(self.mean_score(i, cal), 4),
                        "status": i.status,
                    }
                    for i in self.ideas
                    if i.cells
                ],
                "slots": {
                    "slots": self.slots,
                    "slot_seconds": round(self.slot_seconds, 1),
                    "loop_seconds": round(self.loop_seconds, 1),
                    "utilization": round(
                        self.slot_seconds / max(self.slots * self.loop_seconds, 1.0), 3
                    ),
                },
                "evidence": {
                    "source": self.evidence.source,
                    "verify_spent": round(self.verify_spent, 1),
                    "verify_budget": round(self.verify_budget(), 1),
                    "top_verifications": self.top_verifications,
                    "online": None
                    if self.live is None
                    else {
                        s: {
                            "sigma_new": round(p.sigma_new, 4),
                            "collapse_rate": round(
                                p.collapse_a / max(p.collapse_a + p.collapse_b, 1e-9),
                                4,
                            ),
                        }
                        for s, p in self.live.settings.items()
                    },
                    "verifications": self.verifications(),
                    "report": self.report_summary(),
                },
            },
        }

    def verifications(self) -> list[str]:
        return sorted(
            {
                f"{i.idea_id}@{c['seed']}"
                for i in self.ideas
                for c in i.cells
                if c.get("verify")
            }
        )
