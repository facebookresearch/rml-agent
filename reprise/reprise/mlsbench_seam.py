# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The seam between the agent and an MLS-Bench task.

MLS-Bench owns the workspace, the eval (``tools.test``), the leaderboard and the
run log. This module writes a candidate program into the task's editable
region(s), spends a test on it, reduces the result to the task's own
``score_spec`` scalar, and makes the best candidate the task's final answer.

``mlsbench`` is imported at call time rather than at module scope: it is only on
the import path inside a run's MLS-Bench tree.

The program is the content of the task's editable regions. A task with one
region uses that region's text as is. A task with several regions, in one file
or across files, uses them as one text in which each region follows a marker
line naming it (see :func:`slot_marker`); a candidate is split on those markers
and each region written back to its own place.
"""

from __future__ import annotations

import copy
import importlib
import json
import logging
import math
import re
import signal
import threading
import time
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import FrameType
from typing import Any

import yaml

logger: logging.Logger = logging.getLogger(__name__)

FAIL_CLOSED_SCORE = -1e9
"""Score of a candidate that produced nothing usable. Far below any real
``score_spec`` value so it can never be selected, and finite so arithmetic on
scores stays defined."""

MAX_FREE_REJECTIONS = 8
"""Consecutive candidates rejected before testing (parse or marker errors)
after which a rejection is returned as a decline rather than a failure, so a
search that never produces a parsable program ends instead of looping."""
BASELINE_FALLBACK_ID = "baseline_fallback"
"""Program id of the untouched starting code when it is tested at the end."""
FEEDBACK_CHARS = 600
"""How much of a test's output rides along in the candidate's metrics."""
LEADERBOARD_META_COLS = frozenset({"timestamp", "model", "is_final", "seed"})
BUDGET_SECTION = "\n## Your Budget\n"
"""Where MLS-Bench's task prompt turns from describing the task to describing
its tool budget; the description ends there, since this agent has no tools."""


@dataclass
class EditSlot:
    """One region of the workspace a candidate may replace.

    ``start_line`` and ``end_line`` move with the length of whatever the slots
    above them currently hold, because ``tools.edit`` addresses the file by
    line and a longer candidate pushes everything after it down.
    """

    filename: str
    start_line: int
    end_line: int
    full_file: bool

    @property
    def where(self) -> str:
        if self.full_file:
            return f"the entire file `{self.filename}`"
        return f"lines {self.start_line}-{self.end_line} of `{self.filename}`"


@dataclass
class EditPlan:
    """Every region a candidate replaces, in file order then line order.

    A task with one slot uses that slot's text as is; a task with more uses the
    slots as one text under marker lines (see :func:`slot_marker`).
    """

    slots: list[EditSlot]

    @property
    def multi(self) -> bool:
        return len(self.slots) > 1

    @property
    def files(self) -> list[str]:
        return list(dict.fromkeys(slot.filename for slot in self.slots))

    def by_file(self) -> dict[str, list[EditSlot]]:
        grouped: dict[str, list[EditSlot]] = {}
        for slot in self.slots:
            grouped.setdefault(slot.filename, []).append(slot)
        return grouped

    def describe(self) -> str:
        return ", ".join(
            f"{slot.filename}"
            + ("" if slot.full_file else f":{slot.start_line}-{slot.end_line}")
            for slot in self.slots
        )


def resolve_edit_plan(config_edit: list[dict], task: str) -> EditPlan:
    """The task's editable regions from its ``files`` config.

    Raises when there is nothing to edit or a declared range is malformed;
    a full-file range cannot share its file with line ranges, since the two
    would overlap.
    """
    slots: list[EditSlot] = []
    for entry in config_edit:
        ranges = entry.get("edit") or []
        if not ranges:
            continue
        filename = str(entry["filename"])
        file_slots: list[EditSlot] = []
        for span in ranges:
            if not isinstance(span, dict) or "start" not in span or "end" not in span:
                raise ValueError(
                    f"{filename} in {task} declares an edit range without "
                    f"'start' and 'end': {span!r}"
                )
            start, end = int(span["start"]), int(span["end"])
            full_file = start == -1 and end == -1
            file_slots.append(
                EditSlot(
                    filename=filename,
                    start_line=1 if full_file else start,
                    end_line=-1 if full_file else end,
                    full_file=full_file,
                )
            )
        if len(file_slots) > 1 and any(slot.full_file for slot in file_slots):
            raise ValueError(
                f"{filename} in {task} declares the whole file editable alongside "
                f"{len(file_slots) - 1} line range(s); the ranges would overlap"
            )
        file_slots.sort(key=lambda slot: slot.start_line)
        slots.extend(file_slots)
    if not slots:
        raise ValueError(f"{task} declares no editable file; nothing to edit")
    return EditPlan(slots=slots)


def fit_slot_to_file(slot: EditSlot, text: str) -> None:
    """Set the slot's end to the file as it stands: the whole file for a
    full-file slot, and never past the last line otherwise."""
    total = len(text.splitlines())
    if slot.full_file or slot.end_line < 0 or slot.end_line > total:
        slot.end_line = total


def slot_content(text: str, slot: EditSlot) -> str:
    if slot.full_file:
        return text
    return "\n".join(text.splitlines()[slot.start_line - 1 : slot.end_line])


def slot_marker(index: int, total: int, slot: EditSlot) -> str:
    """The line that introduces slot ``index`` (1-based) of ``total`` in a
    multi-slot program. Matched by :data:`MARKER_RE` on the way back, which
    only reads the two numbers, so a candidate that reflows the rest of the
    line still splits."""
    return f"# ===== SLOT {index}/{total}: {slot.filename} ====="


MARKER_RE = re.compile(
    r"^[ \t]*#[ \t]*=*[ \t]*SLOT[ \t]+(\d+)[ \t]*/[ \t]*(\d+)[ \t]*:.*$", re.M
)


class ProgramFormatError(ValueError):
    """A multi-slot candidate whose markers do not match the plan."""


def assemble_program(plan: EditPlan, texts: dict[str, str]) -> str:
    """The program text for the plan over the files as they stand (``texts``
    keyed by filename): the slot itself for one slot, the marked-up
    concatenation for several."""
    if not plan.multi:
        slot = plan.slots[0]
        return slot_content(texts[slot.filename], slot)
    total = len(plan.slots)
    parts = []
    for index, slot in enumerate(plan.slots, 1):
        parts.append(slot_marker(index, total, slot))
        parts.append(slot_content(texts[slot.filename], slot))
    return "\n".join(parts)


def split_program(plan: EditPlan, code: str) -> list[str]:
    """The per-slot texts of a candidate, in plan order.

    Raises :class:`ProgramFormatError` when the markers are missing, repeated,
    out of order or preceded by anything but whitespace; the message says what
    was expected, and is what the model is shown when it rewrites the program.
    """
    if not plan.multi:
        return [code]
    total = len(plan.slots)
    expected = "\n".join(
        slot_marker(index, total, slot) for index, slot in enumerate(plan.slots, 1)
    )
    matches = list(MARKER_RE.finditer(code))
    found = [(int(m.group(1)), int(m.group(2))) for m in matches]
    if found != [(index, total) for index in range(1, total + 1)]:
        raise ProgramFormatError(
            f"the candidate must contain the {total} marker lines, once each and "
            f"in order, each followed by that slot's new content:\n{expected}\n"
            f"found markers: {found or 'none'}"
        )
    if code[: matches[0].start()].strip():
        raise ProgramFormatError(
            "the candidate must start with the first marker line; nothing may "
            f"precede it (found {code[: matches[0].start()].strip()[:80]!r})"
        )
    segments = []
    for index, match in enumerate(matches):
        stop = matches[index + 1].start() if index + 1 < len(matches) else len(code)
        segment = code[match.end() : stop]
        if segment.startswith("\n"):
            segment = segment[1:]
        if segment.endswith("\n"):
            segment = segment[:-1]
        segments.append(segment)
    return segments


def file_context(text: str, slots: list[EditSlot], first_index: int, total: int) -> str:
    """One file with its slots (numbered from ``first_index`` of ``total``)
    masked; empty for a file that is editable whole, since the program then
    is the file."""
    if any(slot.full_file for slot in slots):
        return ""
    lines = text.splitlines()
    out = [f"# === {slots[0].filename} (read-only context around the program) ==="]
    cursor = 0
    for offset, slot in enumerate(slots):
        out.extend(lines[cursor : slot.start_line - 1])
        which = f"SLOT {first_index + offset}/{total}, " if total > 1 else ""
        out.append(
            f"# ... {which}lines {slot.start_line}-{slot.end_line}: the program "
            "under evolution, shown separately ..."
        )
        cursor = slot.end_line
    out.extend(lines[cursor:])
    return "\n".join(out)


def plan_context(plan: EditPlan, texts: dict[str, str]) -> str:
    """The read-only context the model is shown beside the program: every
    editable file with its slots masked, one after another."""
    total = len(plan.slots)
    blocks = []
    index = 1
    for filename, slots in plan.by_file().items():
        block = file_context(texts[filename], slots, index, total)
        if block:
            blocks.append(block)
        index += len(slots)
    return "\n\n".join(blocks)


def problem_description(task_prompt: str, plan: EditPlan, task: str) -> str:
    """MLS-Bench's own task prompt, minus its tool budget, behind a preamble
    saying which region(s) of which file(s) the candidates replace.

    MLS-Bench's interactive agent is shown this prompt verbatim, so reusing it
    keeps the two answering the same question.
    """
    if not plan.multi:
        slot = plan.slots[0]
        where = (
            "the entire file"
            if slot.full_file
            else f"lines {slot.start_line}-{slot.end_line} (as the file stands now) of"
        )
        preamble = (
            "# Program under evolution\n\n"
            f"The program you are evolving is {where} `{slot.filename}` in the "
            f"MLS-Bench task `{task}` described below. Each candidate you produce "
            "replaces that region verbatim, so it must remain valid at that "
            "position (same indentation and surrounding names) and may not touch "
            "anything outside it. A candidate is scored by running the task's "
            "evaluation commands on the modified workspace; higher combined_score "
            "is better.\n\n"
        )
    else:
        total = len(plan.slots)
        listing = "\n".join(
            f"- `{slot_marker(index, total, slot)}` introduces {slot.where}"
            + ("" if slot.full_file else " (as the file stands now)")
            for index, slot in enumerate(plan.slots, 1)
        )
        preamble = (
            "# Program under evolution\n\n"
            f"The program you are evolving is made of {total} regions of the "
            f"MLS-Bench task `{task}` described below, concatenated in this "
            "order, each introduced by a marker line:\n\n"
            f"{listing}\n\n"
            "Each candidate you produce must keep all marker lines exactly as "
            "written, in that order, with each region's new content directly "
            "below its marker. The marker lines are removed before the regions "
            "are written back: each region replaces its original range "
            "verbatim, so it must remain valid at that position (same "
            "indentation and surrounding names) and may not touch anything "
            "outside it. A candidate is scored by running the task's evaluation "
            "commands on the modified workspace; higher combined_score is "
            "better.\n\n"
        )
    return preamble + task_prompt.split(BUDGET_SECTION, 1)[0].rstrip() + "\n"


def sync_plan_from_tools(plan: EditPlan, tools: Any, texts: dict[str, str]) -> bool:
    """Take the slots' bounds from MLS-Bench's own live editable ranges.

    ``WorkspaceTools`` shifts its protected ranges on every edit (its own and
    the task's pre-edits at setup), so the complement is where the regions
    are now. Returns False, leaving the plan's own bookkeeping in charge,
    when the tools cannot say (a stand-in without the method) or disagree on
    how many regions a file has.
    """
    compute = getattr(tools, "_compute_editable_ranges", None)
    if compute is None:
        return False
    for filename, slots in plan.by_file().items():
        total = len(texts[filename].splitlines())
        try:
            ranges = list(compute(filename, total))
        except Exception as exc:  # noqa: BLE001 - bookkeeping fallback, not a failure
            logger.warning("could not read editable ranges of %s: %s", filename, exc)
            return False
        if len(ranges) != len(slots):
            logger.warning(
                "%s: MLS-Bench reports %d editable range(s) %s but the plan has %d; "
                "keeping the plan's own line bookkeeping",
                filename,
                len(ranges),
                ranges,
                len(slots),
            )
            return False
        for slot, (start, end) in zip(slots, ranges):
            # A task config may declare a range past the end of the file
            # (robo-humanoid-sim2real-algo: lines 39-185 of a 184-line file);
            # MLS-Bench reports it as declared but rejects an edit that reaches
            # past the last line, so the slot stops at the file.
            slot.start_line = max(1, min(int(start), total))
            slot.end_line = max(slot.start_line, min(int(end), total))
    return True


@dataclass(frozen=True)
class ScoreSpecBundle:
    """A task's visible ``score_spec`` and what is needed to apply it."""

    spec: Any
    anchors: Any
    score_record: Callable[[Any, dict, Any], float]


def load_visible_score_spec(
    project_root: Path, task: str, config_task: dict
) -> ScoreSpecBundle:
    """The task's ``score_spec.py`` with the settings of hidden test_cmds
    removed, so the search optimises what the agent is allowed to see while
    grading (done by the runner afterwards) still uses the full spec.

    Raises when the task cannot be scored at all: a run whose reward is
    undefined would still consume its budget and produce a row nothing can
    grade.
    """
    task_dir = project_root / "tasks" / task
    if not (task_dir / "score_spec.py").is_file():
        raise ValueError(f"{task} has no score_spec.py; nothing to optimise")
    anchors_module = importlib.import_module("mlsbench.scoring.anchors")
    evaluate_module = importlib.import_module("mlsbench.scoring.evaluate")
    anchors = anchors_module.BaselineAnchors(task_dir)
    spec = evaluate_module.load_expanded_spec(task_dir, anchors)
    if spec is None:
        raise ValueError(f"{task}'s score_spec.py expands to no score settings")
    hidden = {
        str(entry["label"])
        for entry in config_task.get("test_cmds", [])
        if entry.get("hidden") and "label" in entry
    }
    if hidden:
        spec = copy.deepcopy(spec)
        spec.settings = {
            name: setting
            for name, setting in spec.settings.items()
            if name not in hidden
        }
        if not spec.settings:
            raise ValueError(
                f"{task}'s score_spec.py has no visible settings once hidden "
                f"labels {sorted(hidden)} are excluded"
            )
    return ScoreSpecBundle(
        spec=spec, anchors=anchors, score_record=evaluate_module.score_record
    )


def mean_seed_metrics(entry: dict) -> dict[str, float]:
    """Average each metric over the seeds of one test by the rule the
    leaderboard's ``seed=mean`` row uses (``WorkspaceTools._aggregate_metrics``):
    per key, the mean of the finite values the seeds reported, so a metric a
    seed omitted is averaged over the seeds that have it. The one difference
    is a key with no finite value at all, which that row records as NaN and
    this leaves out, so the score spec sees it as missing rather than NaN."""
    values: dict[str, list[float]] = {}
    for metrics in entry.get("seed_metrics") or []:
        for key, value in metrics.items():
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number):
                values.setdefault(key, []).append(number)
    return {key: sum(found) / len(found) for key, found in values.items()}


def primary_score(
    entry: dict, scoring: ScoreSpecBundle
) -> tuple[float, dict[str, float]]:
    """Reduce one test to the task's benchmark scalar, plus the mean metrics."""
    averaged = mean_seed_metrics(entry)
    if not averaged:
        return FAIL_CLOSED_SCORE, {}
    record = {"seed": "mean", **averaged}
    try:
        return float(
            scoring.score_record(scoring.spec, record, scoring.anchors)
        ), averaged
    except Exception as exc:  # noqa: BLE001 - an unscorable result must not end the run
        logger.error("score_spec rejected the result: %s", exc)
        return FAIL_CLOSED_SCORE, averaged


def fail_closed_metrics(reason: str) -> dict[str, Any]:
    return {"combined_score": FAIL_CLOSED_SCORE, "error": 1.0, "error_msg": reason}


# --------------------------------------------------------------------------
# The starting code's score, from the leaderboard instead of a test.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RootScore:
    score: float
    source: str
    """``leaderboard:<baseline>``, or ``unknown``."""
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def known(self) -> bool:
        return self.source != "unknown"


UNKNOWN_ROOT = RootScore(score=0.0, source="unknown")


def numeric_columns(record: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in record.items():
        if key in LEADERBOARD_META_COLS or str(key).endswith("_std"):
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if math.isfinite(float(value)):
            out[str(key)] = float(value)
    return out


def _row_priority(record: dict) -> tuple[int, bool, bool, str]:
    """Prefer the fullest row, then seed=mean, then final, then the newest:
    the order ``mlsbench.scoring.anchors`` uses to pick a baseline's row."""
    return (
        len(numeric_columns(record)),
        record.get("seed") == "mean",
        str(record.get("is_final", "")).lower() == "true",
        str(record.get("timestamp", "")),
    )


def baseline_rows(records: list[dict], declared: set[str]) -> dict[str, dict]:
    """The best leaderboard row per baseline name (``baseline:<name>`` rows,
    or bare names the task config declares)."""
    groups: dict[str, list[dict]] = {}
    for record in records:
        model = record.get("model")
        if not isinstance(model, str):
            continue
        if model.startswith("baseline:"):
            name = model[len("baseline:") :]
        elif model in declared:
            name = model
        else:
            continue
        if declared and name not in declared:
            continue
        if numeric_columns(record):
            groups.setdefault(name, []).append(record)
    return {name: max(rows, key=_row_priority) for name, rows in groups.items()}


_NO_MATCH = object()


class LabelKeyedRow(dict):
    """A leaderboard row that also answers to a test command's label.

    MLS-Bench's task prompt fills its baseline table by looking each setting's
    label up in the row: as a key, else as a column equal to or ending in
    ``_<label>`` with hyphens turned to underscores. Columns named
    ``test_acc_<label>`` keep the label's hyphens (``test_acc_resnet56-cifar100``),
    so every cell of a hyphenated label reads N/A. Here a label also matches a
    column ending in ``_<label>`` as written; the first column in order matching
    any of the three forms wins. Only ``in`` and ``[]`` see the extra matches:
    ``items()`` and ``get()`` are the row's own.
    """

    def _labelled(self, label: object) -> object:
        if not isinstance(label, str):
            return _NO_MATCH
        norm = label.replace("-", "_")
        for key, value in self.items():
            key = str(key)
            if key == norm or key.endswith("_" + norm) or key.endswith("_" + label):
                return value
        return _NO_MATCH

    def __contains__(self, key: object) -> bool:
        return dict.__contains__(self, key) or self._labelled(key) is not _NO_MATCH

    def __getitem__(self, key: Any) -> Any:
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        found = self._labelled(key)
        if found is _NO_MATCH:
            raise KeyError(key)
        return found


class LabelLookupBoard:
    """A leaderboard whose ``all_records`` rows are :class:`LabelKeyedRow`."""

    def __init__(self, board: Any) -> None:
        self._board = board

    def all_records(self) -> list[dict]:
        return [LabelKeyedRow(r) for r in self._board.all_records()]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._board, name)


def starting_baselines(
    declared: dict[str, dict],
    *,
    task_dir: Path,
    texts: dict[str, str],
    apply_edit_ops: Callable[[str, Path, str], str] | None,
) -> list[str]:
    """Which declared baselines the workspace starts as.

    A rigorous task starts from a template and lists its baselines as edit
    ops over it; a baseline whose ops change an editable file is a different
    program from the start. A baseline with no ops, or whose ops leave every
    editable file as it is, is the start.
    """
    starts: list[str] = []
    for name, config in declared.items():
        ops = (config or {}).get("edit_ops")
        if not ops:
            starts.append(name)
            continue
        edit_file = task_dir / str(ops)
        if apply_edit_ops is None or not edit_file.is_file():
            continue
        try:
            unchanged = all(
                apply_edit_ops(text, edit_file, filename).rstrip() == text.rstrip()
                for filename, text in texts.items()
            )
        except Exception as exc:  # noqa: BLE001 - a broken edit file is not the start
            logger.warning("could not apply %s: %s", edit_file, exc)
            continue
        if unchanged:
            starts.append(name)
    return starts


def resolve_root_score(
    *,
    records: list[dict],
    declared: dict[str, dict],
    task_dir: Path,
    texts: dict[str, str],
    scoring: ScoreSpecBundle,
    apply_edit_ops: Callable[[str, Path, str], str] | None,
) -> RootScore:
    """The starting code's benchmark score from the leaderboard, or unknown.

    With no declared baselines a lone ``baseline:*`` row is taken to be the
    start (a plain task keeps its baseline as the workspace); several
    undeclared rows are ambiguous and the root stays unknown.
    """
    rows = baseline_rows(records, set(declared))
    if declared:
        starts = starting_baselines(
            declared, task_dir=task_dir, texts=texts, apply_edit_ops=apply_edit_ops
        )
        names = [n for n in starts if n in rows]
    else:
        names = list(rows) if len(rows) == 1 else []
    best: RootScore | None = None
    for name in names:
        metrics = numeric_columns(rows[name])
        try:
            score = float(
                scoring.score_record(
                    scoring.spec, {"seed": "mean", **metrics}, scoring.anchors
                )
            )
        except Exception as exc:  # noqa: BLE001 - an unscorable row is no anchor
            logger.warning("score_spec rejected baseline %s: %s", name, exc)
            continue
        if best is None or score > best.score:
            best = RootScore(score=score, source=f"leaderboard:{name}", metrics=metrics)
    return best or UNKNOWN_ROOT


# --------------------------------------------------------------------------
# Free checks before a test is spent.
# --------------------------------------------------------------------------


def static_problems(texts: dict[str, str]) -> str:
    """Why the edited files cannot run, as far as parsing tells, or ``""``."""
    for filename, text in texts.items():
        suffix = Path(filename).suffix.lower()
        try:
            if suffix == ".py":
                compile(text, filename, "exec")
            elif suffix in (".yaml", ".yml"):
                yaml.safe_load(text)
            elif suffix == ".json":
                json.loads(text)
            elif suffix == ".toml":
                tomllib.loads(text)
        except SyntaxError as exc:
            return f"{filename} does not parse: line {exc.lineno}: {exc.msg}"
        except (yaml.YAMLError, json.JSONDecodeError, tomllib.TOMLDecodeError) as exc:
            lines = str(exc).strip().splitlines()
            return f"{filename} does not parse: {lines[0] if lines else type(exc).__name__}"
    return ""


def feedback_digest(output: str, limit: int = FEEDBACK_CHARS) -> str:
    """The tail of a test's output, where the metrics line and any traceback
    end up, small enough to sit in a metrics dict."""
    text = output.strip()
    if len(text) <= limit:
        return text
    return "..." + text[-limit:]


DEFAULT_TEST_TIME = "1:00:00"
"""What MLS-Bench assumes a test command takes when its config does not say."""


def parse_test_time(value: object) -> float:
    """``HH:MM:SS``, ``MM:SS`` or plain seconds, read the way MLS-Bench's own
    ``_parse_time_to_seconds`` reads a test command's ``time``, down to the
    hour it falls back on for anything it cannot parse."""
    parts = str(value).split(":")
    try:
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
        if len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
        return float(parts[0])
    except ValueError:
        return 3600.0


# --------------------------------------------------------------------------
# Spending tests.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalOutcome:
    """What a test said about one candidate.

    ``metrics`` contains ``combined_score``. ``failed`` means the candidate did
    not run to completion (an invalid edit, a crash) as opposed to running and
    scoring badly. ``feedback`` is the test's output, or why there was none.
    """

    metrics: dict[str, Any]
    feedback: str = ""
    failed: bool = False


@dataclass(frozen=True)
class Candidate:
    """One evaluated program and the test it earned."""

    test_index: int
    """1-based position in the tools' test history; what ``submit(n)`` takes."""
    program_id: str
    score: float
    code: str
    failed: bool
    seconds: float = field(default=0.0, compare=False)
    """How long the test took. Out of the comparison: two candidates do not
    differ by having been timed."""


class SlotEvaluator:
    """Scores a candidate by writing it into the slot(s) and running the eval.

    Serialised by a lock: there is one workspace and one test history, and
    ``WorkspaceTools`` is not built for two callers.

    Two distinct ways to come back without a test. A candidate that cannot be
    written or does not parse (``failed=True``) is the candidate's fault: it is
    rejected before a test and may be rewritten. Running out of tests or being
    asked to stop is the run's: it comes back with a fail-closed score and
    ``failed=False``, and the search stops asking. More than
    :data:`MAX_FREE_REJECTIONS` rejections in a row come back the second way.
    """

    def __init__(
        self,
        *,
        tools: Any,
        plan: EditPlan,
        scoring: ScoreSpecBundle,
        run_logger: Any,
        initial_code: str = "",
    ) -> None:
        self.tools = tools
        self.plan = plan
        self.scoring = scoring
        self.run_logger = run_logger
        self.initial_code = initial_code
        self.candidates: list[Candidate] = []
        self.test_seconds: list[float] = []
        self.free_rejections = 0
        self.rejected_total = 0
        self.lock = threading.Lock()
        self._stopping = threading.Event()

    def stop(self) -> None:
        self._stopping.set()

    @property
    def budget_left(self) -> int:
        return int(self.tools.max_tests) - int(self.tools.test_count)

    def can_evaluate_more(self) -> bool:
        """Whether another candidate could still be tested: the run is not
        stopping and a test is left."""
        return not (self._stopping.is_set() or self.tools.done or self.budget_left < 1)

    def read_file(self, filename: str) -> str:
        return self.tools._resolve_workspace_path(filename).read_text()

    def read_files(self) -> dict[str, str]:
        return {filename: self.read_file(filename) for filename in self.plan.files}

    def sync_plan(self) -> None:
        """Bring the slots' bounds in line with the files as they stand."""
        texts = self.read_files()
        for slot in self.plan.slots:
            fit_slot_to_file(slot, texts[slot.filename])
        sync_plan_from_tools(self.plan, self.tools, texts)

    def write_program(self, code: str) -> str:
        """Replace the slot(s) with ``code``; returns the reason it could not
        be done (a marker mismatch, or MLS-Bench's error), or ``""``.

        A file's slots are written bottom-up so each replace addresses lines
        the earlier ones have not moved yet; the bounds are then recomputed
        top-down from the new lengths, and taken from MLS-Bench's own live
        ranges where it can report them.
        """
        try:
            segments = split_program(self.plan, code)
        except ProgramFormatError as exc:
            return str(exc)[:600]
        by_slot = dict(zip(map(id, self.plan.slots), segments))
        self.sync_plan()
        for filename, slots in self.plan.by_file().items():
            new_lengths: dict[int, int] = {}
            for slot in sorted(slots, key=lambda s: s.start_line, reverse=True):
                # An empty region would delete its lines and leave nothing to
                # address next time; one blank line keeps the slot in place.
                segment = by_slot[id(slot)] or "\n"
                result = self.tools.edit(
                    op="replace",
                    filename=filename,
                    content=segment,
                    start_line=slot.start_line,
                    end_line=slot.end_line,
                )
                if isinstance(result, str) and result.startswith("ERROR"):
                    return result[:300]
                new_lengths[id(slot)] = max(len(segment.splitlines()), 1)
            shift = 0
            for slot in slots:
                old_length = slot.end_line - slot.start_line + 1
                slot.start_line += shift
                slot.end_line = slot.start_line + new_lengths[id(slot)] - 1
                shift += new_lengths[id(slot)] - old_length
        texts = self.read_files()
        sync_plan_from_tools(self.plan, self.tools, texts)
        return static_problems(texts)

    def evaluate(self, code: str, program_id: str) -> EvalOutcome:
        with self.lock:
            return self._evaluate_locked(code, program_id)

    def _evaluate_locked(self, code: str, program_id: str) -> EvalOutcome:
        before = int(self.tools.test_count)
        outcome = self._run_candidate(code, program_id)
        if int(self.tools.test_count) != before:
            self.free_rejections = 0
            with_feedback: dict[str, Any] = {
                **outcome.metrics,
                "feedback": feedback_digest(outcome.feedback),
            }
            return EvalOutcome(
                metrics=with_feedback, feedback=outcome.feedback, failed=outcome.failed
            )
        if outcome.failed:
            self.free_rejections += 1
            self.rejected_total += 1
            logger.info(
                "candidate %s rejected before testing: %s",
                program_id,
                outcome.feedback[:200],
            )
            if self.free_rejections > MAX_FREE_REJECTIONS:
                return EvalOutcome(
                    metrics=outcome.metrics,
                    feedback=outcome.feedback
                    + f"\n({self.free_rejections} candidates in a row rejected before "
                    "testing; counted as a completed iteration)",
                )
        return outcome

    def test_baseline(self) -> Candidate | None:
        """Spend a test on the untouched starting code; the caller holds the lock."""
        outcome = self._run_candidate(self.initial_code, BASELINE_FALLBACK_ID)
        logger.info("baseline fallback: %s", outcome.feedback[:200])
        last = self.candidates[-1] if self.candidates else None
        return (
            last
            if last is not None and last.program_id == BASELINE_FALLBACK_ID
            else None
        )

    def _run_candidate(self, code: str, program_id: str) -> EvalOutcome:
        """Write ``code`` into the slots and spend a test on it."""
        if self._stopping.is_set():
            return self._out_of_budget("the run is stopping")
        if self.tools.done or self.budget_left <= 0:
            return self._out_of_budget(
                f"test budget exhausted ({self.tools.test_count}/{self.tools.max_tests})"
            )
        if not code.strip():
            return EvalOutcome(
                metrics=fail_closed_metrics("empty candidate"),
                feedback="the candidate is empty",
                failed=True,
            )
        edit_error = self.write_program(code)
        if edit_error:
            return EvalOutcome(
                metrics=fail_closed_metrics(edit_error),
                feedback=f"MLS-Bench rejected the edit: {edit_error}",
                failed=True,
            )
        started = time.monotonic()
        output = str(self.tools.test())
        elapsed = time.monotonic() - started
        self.test_seconds.append(elapsed)
        entry = self.tools.latest_test_history_entry()
        if entry is None:
            return EvalOutcome(
                metrics=fail_closed_metrics("no test history"),
                feedback=output,
                failed=True,
            )
        score, averaged = primary_score(entry, self.scoring)
        failed = bool(entry.get("had_failures"))
        metrics: dict[str, Any] = {"combined_score": score}
        metrics.update((k, v) for k, v in averaged.items() if k != "combined_score")
        if failed:
            metrics["_had_failures"] = 1.0
        candidate = Candidate(
            test_index=int(self.tools.test_count),
            program_id=program_id,
            score=score,
            code=code,
            failed=failed,
            seconds=elapsed,
        )
        self.candidates.append(candidate)
        self._log(candidate, entry, output, metrics)
        return EvalOutcome(metrics=metrics, feedback=output, failed=failed)

    def _out_of_budget(self, reason: str) -> EvalOutcome:
        logger.info("not evaluating: %s", reason)
        return EvalOutcome(metrics=fail_closed_metrics(reason), feedback=reason)

    def _log(
        self, candidate: Candidate, entry: dict, output: str, metrics: dict
    ) -> None:
        """Mirror the interactive agent's messages.jsonl shape, so the same
        tooling reads both."""
        step = len(self.candidates)
        self.run_logger.log_assistant(
            step,
            {
                "name": "test_candidate",
                "input": {
                    "program_id": candidate.program_id,
                    "test": candidate.test_index,
                },
            },
        )
        self.run_logger.log_tool_result(
            step,
            f"metrics={metrics}\n\n{output[:2000]}",
            meta={"test_history_entry": entry, "candidate_metrics": metrics},
        )
        for filename in self.plan.files:
            try:
                self.run_logger.log_file_snapshot(
                    step, filename, self.read_file(filename)
                )
            except OSError as exc:
                logger.warning("could not snapshot %s: %s", filename, exc)

    def best(self) -> Candidate | None:
        """Highest-scoring candidate that ran cleanly, else the highest at all:
        a partially failed test may still carry metrics worth a final row. A
        fail-closed score is no candidate at all; finalising one would write a
        sentinel row worse than the empty finals the tools record otherwise."""
        scored = [c for c in self.candidates if c.score > FAIL_CLOSED_SCORE]
        clean = [c for c in scored if not c.failed] or scored
        return max(clean, key=lambda c: c.score, default=None)


FINALIZE_LOCK_TIMEOUT = 240.0
"""How long to wait for a running eval before giving up on a final row. The
runner allows 300 s between SIGTERM and SIGKILL, and the bookkeeping after the
lock needs a few of those."""


def finalize_submission(
    evaluator: SlotEvaluator, tools: Any, *, lock_timeout: float = FINALIZE_LOCK_TIMEOUT
) -> Candidate | None:
    """Make the best candidate the task's final answer.

    ``submit(n)`` finalises an existing test, so no eval is spent here unless
    nothing scored and a test is left, in which case the untouched baseline
    is tested first; the workspace is put back to the chosen candidate so it
    matches the row.

    Both steps go through ``WorkspaceTools``, which is built for one caller,
    so they only happen under the evaluator's lock. If an eval is still
    running when the run is stopped, the lock is not obtained in time and the
    final row is skipped rather than written concurrently with that eval; the
    scorer then falls back to the latest non-final row, which is exactly what
    happens to MLS-Bench's interactive agent when its budget runs out.
    """
    if not evaluator.lock.acquire(timeout=lock_timeout):
        print(
            f"[reprise] an eval is still running after {lock_timeout:.0f}s; "
            "not finalising over it"
        )
        return evaluator.best()
    try:
        best = evaluator.best()
        if (
            best is None
            and evaluator.initial_code
            and not tools.done
            and evaluator.budget_left >= 1
            and not evaluator._stopping.is_set()
        ):
            # Not while stopping: the runner's grace period is minutes and a
            # test can be hours.
            print("[reprise] no candidate scored; testing the baseline")
            evaluator.test_baseline()
            best = evaluator.best()
        if best is not None and not tools.done:
            error = evaluator.write_program(best.code)
            if error:
                print(f"[reprise] could not restore the best candidate: {error}")
            print(str(tools.submit(n=best.test_index, _force=True))[:500])
        tools.record_zero_if_no_finals()
    finally:
        evaluator.lock.release()
    return best


def load_global_config(path: Path, *, model: str, verbose: bool) -> dict[str, Any]:
    """MLS-Bench's runtime config with the run's model injected, the way its
    own ``cmd_agent`` does before handing it to an agent."""
    config = yaml.safe_load(path.read_text()) or {}
    config["model"] = model
    config["verbose"] = verbose
    config.setdefault("allow_web_search", False)
    config.setdefault("extra_context", None)
    config.setdefault("hide_hidden", False)
    return config


def install_stop_signal(agent: Any) -> None:
    """Turn the runner's SIGTERM (the task's wall-clock budget) into an orderly
    stop: no new tests, the search unwound, the best candidate submitted."""

    def handler(signum: int, frame: FrameType | None) -> None:
        agent.request_stop()
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, handler)
