# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Training runs of candidate programs on MLS-Bench's local GPU scheduler (§4.1, §4.4).

A run trains one setting exactly as the task's test runs it: the setting's own
test command, all of its data and its whole schedule, in a private copy of the
workspace with the candidate written in, scored by the test accuracy it reports.
Runs go through MLS-Bench's own GPU scheduler, so they never collide with a
test. Every run's GPU seconds, and the final test's, go into one ledger.
"""

from __future__ import annotations

import difflib
import logging
import math
import re
import shutil
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from .mlsbench_seam import (
    assemble_program,
    DEFAULT_TEST_TIME,
    EditPlan,
    EditSlot,
    parse_test_time,
    ProgramFormatError,
    split_program,
    static_problems,
)

logger: logging.Logger = logging.getLogger(__name__)

DEAD_STOPS: tuple[str, ...] = ("nan", "crash")
OUTPUT_TAIL_CHARS = 1500
POLL_DEADLINE = 1e-6
"""Seconds ``cell_done`` lets the executor's wait run: past by its first deadline check."""


class LabUnavailable(RuntimeError):
    """The task or the runtime cannot run cells."""


@dataclass(frozen=True)
class Unit:
    """A setting a run can train (a visible one, or a held-out one when the search
    may measure it)."""

    label: str
    compute: float = 1.0
    """GPUs its test command takes."""
    seconds: float = 0.0
    """Wall-clock seconds of one run, from ``--unit-seconds`` or its declared time;
    times ``compute`` gives its GPU seconds."""


@dataclass(frozen=True)
class Shard:
    """What a run trains on: ``<setting>@1``, all of the setting's data for its
    whole schedule."""

    shard_id: str


@dataclass(frozen=True)
class Cell:
    """One run's place: the shard it trains on and the setting that trains it."""

    shard_id: str
    unit: str


@dataclass
class CellResult:
    shard_id: str
    unit: str
    seed: int
    accuracy: float | None
    """Test accuracy of the run, in percent, as the task's metric."""
    seconds: float
    stop: str = ""
    """Empty when the run reported an accuracy; else nan or crash."""
    output: str = ""

    @property
    def dead(self) -> bool:
        return self.accuracy is None or self.stop in DEAD_STOPS


@dataclass
class CellJob:
    cell_id: str
    shard: Shard
    unit: Unit
    seed: int
    texts: dict[str, str]


@dataclass
class GpuLedger:
    """Every GPU job a run paid for: runs and tests."""

    entries: list[dict[str, Any]] = field(default_factory=list)

    def add(self, kind: str, gpu_seconds: float, **meta: Any) -> None:
        self.entries.append(
            {"kind": kind, "gpu_seconds": round(float(gpu_seconds), 1), **meta}
        )

    @property
    def total(self) -> float:
        return sum(float(e["gpu_seconds"]) for e in self.entries)

    def by_kind(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for entry in self.entries:
            kind = str(entry["kind"])
            totals[kind] = round(totals.get(kind, 0.0) + float(entry["gpu_seconds"]), 1)
        return totals


# --------------------------------------------------------------------------
# Programs and outputs: no MLS-Bench needed.
# --------------------------------------------------------------------------


def program_texts(plan: EditPlan, base: Mapping[str, str], code: str) -> dict[str, str]:
    """The editable files with ``code`` written into the plan's slots.

    What ``SlotEvaluator.write_program`` does through ``tools.edit``, done on
    copies, so a run never touches the workspace a test runs from. Raises
    :class:`ProgramFormatError` as ``split_program`` does.
    """
    by_slot = dict(zip(map(id, plan.slots), split_program(plan, code)))
    texts = dict(base)
    for filename, slots in plan.by_file().items():
        if slots[0].full_file:
            segment = by_slot[id(slots[0])]
            texts[filename] = segment if segment.endswith("\n") else segment + "\n"
            continue
        lines = texts[filename].splitlines()
        for slot in sorted(slots, key=lambda s: s.start_line, reverse=True):
            # As in write_program: an empty region keeps one blank line.
            lines[slot.start_line - 1 : slot.end_line] = (
                by_slot[id(slot)] or "\n"
            ).splitlines() or [""]
        texts[filename] = "\n".join(lines) + "\n"
    return texts


def check_program(plan: EditPlan, base: Mapping[str, str], code: str) -> str:
    """Why ``code`` cannot run, as far as its markers and parsing tell, or ``""``."""
    try:
        texts = program_texts(plan, base, code)
    except ProgramFormatError as exc:
        return str(exc)[:600]
    return static_problems(texts)


def reference_code(
    plan: EditPlan, base: Mapping[str, str], reference: Mapping[str, str]
) -> str:
    """The program the reference files hold. A baseline's edit ops replace a slot
    with however many lines they bring, so its slots sit elsewhere in the reference
    files than in the starting code: cut at the starting code's line numbers, a slot
    that shrank takes the lines after it along and one that grew is cut short.
    ``slot_in`` places each slot by the nearest unchanged lines instead."""
    slots = [
        slot
        if slot.full_file
        else slot_in(slot, base[slot.filename], reference[slot.filename])
        for slot in plan.slots
    ]
    return assemble_program(EditPlan(slots=slots), dict(reference))


def slot_in(slot: EditSlot, base: str, edited: str) -> EditSlot:
    """``slot`` of ``base`` where it falls in ``edited``: each end follows the nearest
    unchanged line outside it (difflib), however the edits changed slot lengths."""
    a, b = base.splitlines(), edited.splitlines()
    to_b: dict[int, int] = {}
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for tag, i1, i2, j1, _ in matcher.get_opcodes():
        if tag == "equal":
            to_b.update({i1 + k: j1 + k for k in range(i2 - i1)})
    first, last = slot.start_line - 1, slot.end_line - 1
    before = next((to_b[i] for i in range(first - 1, -1, -1) if i in to_b), -1)
    after = next((to_b[i] for i in range(last + 1, len(a)) if i in to_b), len(b))
    return replace(slot, start_line=before + 2, end_line=after)


_METRIC_RE: re.Pattern[str] = re.compile(
    r"TEST_METRICS:.*?\btest_acc=(\S+?)(?:[,\s]|$)"
)


def parse_run_output(output: str, exit_code: int) -> tuple[float | None, str]:
    """A run's test accuracy and stop reason from its ``TEST_METRICS:`` line."""
    found = _METRIC_RE.findall(output)
    value: float | None = None
    if found and exit_code == 0:
        try:
            value = float(found[-1])
        except ValueError:
            value = None
    if value is not None and not math.isfinite(value):
        return None, "nan"
    if value is None:
        return None, "crash"
    return value, ""


def test_gpu_seconds(
    metrics: Mapping[str, Any], entries: Sequence[Mapping[str, Any]], seeds: int
) -> float:
    """GPU seconds of one ``tools.test``: each command's mean elapsed per seed
    (``elapsed_<label>`` in its metrics) times its GPUs, times the seeds."""
    compute = {
        str(e.get("label")): float(e.get("compute", 1.0) or 1.0) for e in entries
    }
    total = 0.0
    for key, value in metrics.items():
        if key.startswith("elapsed_") and isinstance(value, (int, float)):
            total += float(value) * compute.get(key[len("elapsed_") :], 1.0)
    return total * max(seeds, 1)


# --------------------------------------------------------------------------
# Running cells.
# --------------------------------------------------------------------------


@dataclass
class CellHandle:
    """A cell submitted to the backend and not yet collected."""

    job: CellJob
    token: Any
    """What the backend needs to poll and collect it."""
    started: float


class Backend(Protocol):
    def units(self) -> list[Unit]: ...

    def run_cells(self, jobs: Sequence[CellJob]) -> list[CellResult]: ...

    def start_cell(self, job: CellJob) -> CellHandle: ...

    def cell_done(self, handle: CellHandle) -> bool: ...

    def finish_cell(self, handle: CellHandle) -> CellResult: ...


def _retarget(text: str, old: Path, new: Path) -> str:
    """``text`` with the path ``old`` replaced by ``new`` wherever it is a whole
    path component, so a sibling sharing its prefix is left alone."""
    pattern = re.escape(str(old)) + r"(?=$|/|\s|['\"])"
    return re.sub(pattern, str(new).replace("\\", "\\\\"), text)


class SchedulerBackend:
    """Cells on MLS-Bench's local GPU scheduler, built the way ``tools.test``
    builds a command: the same conda wrapping, path mapping and environment
    (``tools._build_local_exec_spec``), with the test's script pointed at a
    private copy of the workspace."""

    def __init__(
        self,
        *,
        tools: Any,
        plan: EditPlan,
        root_dir: Path,
        seed: int,
        unit_seconds: Mapping[str, float],
        held_out: bool = False,
    ) -> None:
        """``held_out`` also makes units of the hidden test commands, for a search
        that is allowed to measure them."""
        self.tools = tools
        self.plan = plan
        self.root_dir = root_dir
        self.seed = seed
        self.unit_seconds = dict(unit_seconds)
        entries = getattr(tools, "test_cmd_entries", None) or []
        self.entries: dict[str, dict[str, Any]] = {
            str(e["label"]): e
            for e in entries
            if isinstance(e, dict) and (held_out or not e.get("hidden"))
        }

    def _require_scheduler(self) -> Any:
        executor = getattr(self.tools, "slurm_executor", None)
        if (
            getattr(self.tools, "container_runtime", "local") != "local"
            or executor is None
        ):
            raise LabUnavailable(
                "runs need MLS-Bench's local runtime with its GPU scheduler"
            )
        return executor

    def _spec(self, label: str, seed: int) -> tuple[list[str], dict[str, str], str]:
        """(command, environment, the text of the translated script it runs)."""
        cmd, _, env = self.tools._build_local_exec_spec(self.entries[label], seed)
        cmd = list(cmd)
        if len(cmd) < 2 or cmd[-2] != "bash":
            raise LabUnavailable(f"unexpected local command for {label}: {cmd}")
        return cmd, dict(env), Path(cmd[-1]).read_text()

    def units(self) -> list[Unit]:
        self._require_scheduler()
        if not self.entries:
            raise LabUnavailable("the task has no visible test command")
        units: list[Unit] = []
        for label, entry in self.entries.items():
            # Built here so a command this backend cannot run fails before the search.
            self._spec(label, self.seed)
            units.append(
                Unit(
                    label=label,
                    compute=float(entry.get("compute", 1.0) or 1.0),
                    seconds=float(
                        self.unit_seconds.get(label)
                        or parse_test_time(entry.get("time", DEFAULT_TEST_TIME))
                    ),
                )
            )
        return units

    def _workspace_root(self) -> Path:
        first = self.plan.files[0]
        resolved = Path(self.tools._resolve_workspace_path(first)).resolve()
        return resolved.parents[len(Path(first).parts) - 1]

    def _prepare(self, job: CellJob) -> tuple[dict[str, Any], Path]:
        """The cell's private copy of the package with the candidate written in, its
        script, and its scheduler command."""
        cmd, env, script = self._spec(job.unit.label, job.seed)
        root, cell_dir = self._workspace_root(), self.root_dir / "cells" / job.cell_id
        if cell_dir.exists():
            shutil.rmtree(cell_dir)
        top = Path(self.plan.files[0]).parts[0]
        shutil.copytree(
            root / top,
            cell_dir / top,
            ignore=shutil.ignore_patterns(
                "__pycache__", "out", "output", "*.pt", "*.pth", "*.ckpt"
            ),
        )
        for filename, text in job.texts.items():
            (cell_dir / filename).write_text(text)
        run = cell_dir / "run_cell.sh"
        run.write_text(_retarget(script, root, cell_dir))
        run.chmod(0o755)
        group = {
            "label": job.cell_id,
            "compute": job.unit.compute,
            "time": self.entries[job.unit.label].get("time", DEFAULT_TEST_TIME),
            "use_cuda": True,
            "local_cmd": [*cmd[:-1], str(run)],
            "local_cwd": str(cell_dir / top),
            "local_env": {**env, "OUTPUT_DIR": str(cell_dir / "output")},
        }
        return group, cell_dir / "job"

    def start_cell(self, job: CellJob) -> CellHandle:
        """Submit one cell without waiting for it."""
        executor = self._require_scheduler()
        group, out_dir = self._prepare(job)
        job_id = executor.submit_group([group], f"reprise-cell-{job.cell_id}", out_dir)
        return CellHandle(job, (out_dir, job_id), time.monotonic())

    def cell_done(self, handle: CellHandle) -> bool:
        """Whether the scheduler has finished the cell. The executor's wait polls the
        job's state once before it checks its deadline, so a deadline already past is
        one non-blocking poll; it answers TIMEOUT while the job is queued or runs."""
        executor = self._require_scheduler()
        try:
            state = executor.wait_for_job(handle.token[1], timeout=POLL_DEADLINE)
        except (OSError, RuntimeError, ValueError) as exc:
            logger.warning("polling cell %s failed: %s", handle.job.cell_id, exc)
            return False
        return str(state).upper() != "TIMEOUT"

    def finish_cell(self, handle: CellHandle) -> CellResult:
        out_dir, _ = handle.token
        return self._collect(
            handle.job, out_dir, self._require_scheduler(), handle.started
        )

    def run_cells(self, jobs: Sequence[CellJob]) -> list[CellResult]:
        """Submit every job, then wait for each; the scheduler runs them side by side."""
        executor = self._require_scheduler()
        submitted = []
        for job in jobs:
            group, out_dir = self._prepare(job)
            job_id = executor.submit_group(
                [group], f"reprise-cell-{job.cell_id}", out_dir
            )
            submitted.append((job, out_dir, job_id, time.monotonic()))
        results: list[CellResult] = []
        for job, out_dir, job_id, started in submitted:
            try:
                executor.wait_for_job(job_id)
            except (OSError, RuntimeError, ValueError) as exc:
                logger.warning("waiting on cell %s failed: %s", job.cell_id, exc)
            results.append(self._collect(job, out_dir, executor, started))
        return results

    def _collect(
        self, job: CellJob, out_dir: Path, executor: Any, started: float
    ) -> CellResult:
        label = job.cell_id
        output = str(executor.read_outputs(out_dir, [label]).get(label, ""))
        exit_code = int(executor.read_exit_codes(out_dir).get(label, -1))
        elapsed = executor.read_elapsed(out_dir).get(label)
        cell_dir = self.root_dir / "cells" / job.cell_id
        accuracy, stop = parse_run_output(output, exit_code)
        # A cell's checkpoints are never read again; a long search would otherwise
        # keep every one of them on disk.
        for checkpoint in [*cell_dir.rglob("*.pt"), *cell_dir.rglob("*.pth")]:
            checkpoint.unlink(missing_ok=True)
        return CellResult(
            shard_id=job.shard.shard_id,
            unit=job.unit.label,
            seed=job.seed,
            accuracy=accuracy,
            seconds=float(elapsed) if elapsed else time.monotonic() - started,
            stop=stop,
            output=output[-OUTPUT_TAIL_CHARS:],
        )


class CellLab:
    """The settings runs can train, the runs on them and the GPU ledger."""

    def __init__(
        self,
        backend: Backend,
        *,
        plan: EditPlan,
        base_texts: Mapping[str, str],
        reference_texts: Mapping[str, str],
        reference_source: str,
        seed: int,
        full_test_seconds: float = 0.0,
    ) -> None:
        self.backend = backend
        self.plan = plan
        self.base_texts = dict(base_texts)
        self.reference_texts = dict(reference_texts)
        self.reference_source = reference_source
        self.seed = seed
        self.full_test_seconds = full_test_seconds
        self.units: list[Unit] = []
        self.shards: list[Shard] = []
        self.ledger = GpuLedger()

    def setup(self) -> None:
        self.units = self.backend.units()
        self.shards = [Shard(shard_id=f"{u.label}@1") for u in self.units]

    def shard_map(self) -> dict[str, Shard]:
        return {s.shard_id: s for s in self.shards}

    def unit_map(self) -> dict[str, Unit]:
        return {u.label: u for u in self.units}

    def check_program(self, code: str) -> str:
        return check_program(self.plan, self.base_texts, code)

    def job(
        self, cell_id: str, cell: Cell, texts: dict[str, str], seed: int
    ) -> CellJob:
        return CellJob(
            cell_id=re.sub(r"[^A-Za-z0-9_.-]", "_", cell_id),
            shard=self.shard_map()[cell.shard_id],
            unit=self.unit_map()[cell.unit],
            seed=seed,
            texts=texts,
        )

    def run(self, kind: str, jobs: list[CellJob], idea: str = "") -> list[CellResult]:
        """Run every job to its end, side by side, and book each."""
        results = self.backend.run_cells(jobs)
        for job, result in zip(jobs, results):
            self._book(kind, job, result, idea)
        return results

    def start(self, job: CellJob) -> CellHandle:
        """Submit one cell; ``finish`` books it once ``done`` says it has ended."""
        return self.backend.start_cell(job)

    def done(self, handle: CellHandle) -> bool:
        return self.backend.cell_done(handle)

    def finish(self, kind: str, handle: CellHandle, idea: str = "") -> CellResult:
        result = self.backend.finish_cell(handle)
        self._book(kind, handle.job, result, idea)
        return result

    def _book(self, kind: str, job: CellJob, result: CellResult, idea: str) -> None:
        self.ledger.add(
            kind,
            result.seconds * job.unit.compute,
            idea=idea,
            shard=job.shard.shard_id,
            setting=job.unit.label,
            seed=job.seed,
            stop=result.stop,
        )

    def state(self) -> dict[str, Any]:
        return {"ledger": self.ledger.entries}
