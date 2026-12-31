# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""What the search keeps: the run's settings, the hypotheses with their runs, and the
questions every component asks of them (§4.1, §4.4).

``SearchState`` is the root of the search class: ``MeasurementMixin`` (§4.3),
``VerificationMixin`` (§4.4) and ``MemoryMixin`` (§4.5) build on it in that order,
and ``search.ProbeSearch`` completes them.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TYPE_CHECKING

from .lab import CellHandle, CellLab
from .mlsbench_seam import ScoreSpecBundle

if TYPE_CHECKING:
    from .measurement import Params

BASELINE_IDEA = "baseline_reference"
"""Id of the strongest baseline, measured like a candidate but never submitted."""


@dataclass
class RepriseSettings:
    """What the command line sets; everything else is fixed by the method."""

    gpu_budget_seconds: float = 0.0
    """GPU seconds for the whole run, the final test included."""
    unit_seconds: dict[str, float] = field(default_factory=dict)
    """Wall-clock seconds of one full-data run per test command label; GPU seconds are
    this times the command's ``compute``."""
    probe_noise: float = 0.5
    """One run's seed noise (SD of its accuracy, in points) on a setting
    ``probe_noise_by_setting`` does not name."""
    probe_noise_by_setting: dict[str, float] = field(default_factory=dict)
    probe_held_out_runs: bool = False
    """A candidate measured on every visible setting is run on the held-out ones too,
    the way MLS-Bench shows an agent their accuracies with every test unless
    ``hide_hidden`` is set (then this is off)."""
    evidence: str = "hand"
    """The reliability parameters of the measurement model (§4.3): a JSON of fitted
    parameters keyed by task, or "hand" for the hand-set ones."""
    probe_slots: int = 8
    """Runs kept going at once; a slot is refilled as soon as its run ends."""
    llm_workers: int = 2
    """Model requests that may run at once beside the runs."""
    log_prompts: bool = False
    """Write each model request's prompt into ``llm_calls.jsonl`` next to its reply."""


@dataclass
class Idea:
    idea_id: str
    title: str
    rationale: str = ""
    falsifier: str = ""
    expected: str = ""
    action: str = "propose"
    parents: list[str] = field(default_factory=list)
    code: str = ""
    notes: str = ""
    test_index: int | None = None
    score: float | None = None
    """The task's visible benchmark scalar, or None for a test that produced none."""
    effects: dict[str, float] = field(default_factory=dict)
    """Per setting: its last clean run's accuracy minus the best baseline's; after
    the final test, its score there minus the reference's."""
    status: str = "untested"
    """untested, probed, falsified, dead (a run that died), rejected (never
    written), or after the final test kept or dropped."""
    feedback: str = ""
    wave: int | None = None
    """The proposal that made it; None for the measured baseline."""
    cells: list[dict[str, Any]] = field(default_factory=list)
    """Its runs, each one setting at one seed, with what was predicted for it."""
    family: str = ""
    """The method family the model put it in."""
    predicted: dict[str, float] = field(default_factory=dict)
    """Its predicted accuracy per scored setting minus the best baseline's, in
    accuracy points, stated before it was run."""
    spread: float | None = None
    predicted_blind: dict[str, float] = field(default_factory=dict)
    """The proposal's prediction, before the written program was set against
    measured programs (``predict_from_records``)."""


@dataclass(frozen=True)
class Reference:
    """What effects are measured against."""

    source: str
    total: float | None = None
    settings: dict[str, float] = field(default_factory=dict)
    baselines: dict[str, str] = field(default_factory=dict)
    """Per setting, the baseline its cells run as the reference, when each
    setting has its own; empty when one baseline is the reference everywhere."""


@dataclass
class TaskContext:
    description: str
    """MLS-Bench's task prompt without its tool budget, behind the region preamble."""
    surroundings: str
    program: str
    settings: list[str]
    multi_region: bool


@dataclass
class InFlight:
    """A probe the slotted loop submitted and has not collected."""

    handle: CellHandle
    idea: Idea
    setting: str
    seed: int
    kind: str
    """"probe" (at the task's seed), or "verify" for a fresh-seed verification."""
    gain: float
    prior: tuple[float, float]
    cost: float


def fenced(text: str) -> str:
    return "```\n" + text.rstrip("\n") + "\n```"


class SearchState:
    """The candidates, their runs and the run's budget, as every component reads them.

    ``ProbeSearch.__init__`` sets these attributes; they are declared here so the
    components that read them can be checked on their own.
    """

    settings: RepriseSettings
    context: TaskContext
    lab: CellLab
    state_path: Path | None
    ideas: list[Idea]
    exhausted: bool
    finishing: bool
    """Set once the final choice starts; the budget held back for it is then
    spendable."""
    final: dict[str, Any]
    full_scoring: ScoreSpecBundle
    noise: float
    noise_by_setting: dict[str, float]
    visible: list[str]
    held_out: list[str]
    held_out_runs: list[str]
    metric: dict[str, str]
    """Per setting, the baseline table's column of its test accuracy."""
    table: dict[str, dict[str, float]]
    """Per baseline, its accuracy on each setting."""
    best: dict[str, float]
    floor: dict[str, float]
    reference_score: float
    collapse_effect: float
    verify_spent: float
    top_verifications: int
    inflight: list[InFlight]
    busy: set[str]
    """Ideas a model request is writing or re-predicting: not to be scheduled."""
    rng: random.Random
    evidence: Params
    live: Params | None
    """The parameters refreshed by this run's own runs (``refresh_online``)."""
    _siblings: dict[tuple[str, int, int], list[str]]
    _next_id: int

    @property
    def scored(self) -> list[str]:
        """The settings a candidate is judged on: held-out ones by prediction alone,
        unless a probe can run them."""
        return self.visible + self.held_out

    @property
    def tested(self) -> list[str]:
        """The settings a candidate is measured on before it can take the test: the
        visible ones, then the held-out ones a probe can run, as a test runs them."""
        return self.visible + self.held_out_runs

    def alive_candidates(self) -> list[Idea]:
        return [i for i in self.ideas if i.status not in ("rejected", "dead")]

    def measured(self, idea: Idea) -> set[str]:
        return {
            c["setting"]
            for c in idea.cells
            if int(c.get("seed", self.lab.seed)) == self.lab.seed
        }

    def measured_everywhere(self, idea: Idea) -> bool:
        return set(self.tested) <= self.measured(idea)

    def new_idea(
        self,
        entry: Mapping[str, Any],
        *,
        action: str = "propose",
        parents: Sequence[str] = (),
    ) -> Idea:
        self._next_id += 1
        return Idea(
            idea_id=f"idea_{self._next_id}",
            title=str(entry.get("title") or f"idea {self._next_id}")[:200],
            rationale=str(entry.get("rationale") or ""),
            falsifier=str(entry.get("falsifier") or ""),
            expected=str(entry.get("expected") or ""),
            action=action,
            parents=list(parents),
        )

    def probe(
        self, chosen: Sequence[tuple[Idea, str, float]], seed: int | None = None
    ) -> int:
        """Run each chosen (candidate, setting, gain) to its end; ``ProbeSearch``."""
        raise NotImplementedError

    def save(self) -> None:
        """Write the search's state out; ``ProbeSearch``."""
        raise NotImplementedError
