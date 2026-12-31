# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Core data model shared by every module.

The central object is `Claim`: a *scoped, revisable* proposition with signed
evidence. This mirrors AutoGuide's context-conditional guidelines (Fu et al.,
NeurIPS 2024) and Kumiho's versioned belief store (arXiv:2603.17244); we claim
no novelty for the data structure itself. The novel part lives in
`decmem.memory.dec_mem`, which conditions *what gets written* on a
posterior over the latent cause of a negative outcome.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Cause(str, Enum):
    """Latent cause of an episode outcome, i.e. the set Z of the paper.

    NONE denotes a positive outcome (the intervention genuinely helped). The
    other four are the competing explanations of an *unsuccessful* outcome that
    a memory without attribution collapses into a single failure bit.
    """

    NONE = "none"
    HYP = "hyp"  # the hypothesis is genuinely false in this scope
    HNS = "hns"  # harness: the implementation or execution environment broke
    CPT = "cpt"  # compute: the allocation was too small for the effect to appear
    MSN = "msn"  # measurement: the wrong metric or split was scored

    @staticmethod
    def negative_causes() -> list["Cause"]:
        return [Cause.HYP, Cause.HNS, Cause.CPT, Cause.MSN]


# Budget levels, ordered. The value is the fraction of the task's full budget.
BUDGET_LEVELS: dict[str, float] = {"xs": 0.25, "sm": 0.5, "md": 1.0, "lg": 2.0}
BUDGET_ORDER: list[str] = ["xs", "sm", "md", "lg"]


@dataclass(frozen=True)
class Scope:
    """Experimental regime under which a claim is asserted.

    Scope containment is what lets DEC-MEM *narrow* a claim instead of killing
    it: evidence gathered at budget `sm` cannot refute a claim at budget `lg`.
    """

    task: str
    model: str = "*"
    budget: str = "*"
    metric: str = "*"

    def key(self) -> str:
        return f"{self.task}|{self.model}|{self.budget}|{self.metric}"

    def __str__(self) -> str:  # pragma: no cover - display only
        return self.key()

    @staticmethod
    def _field_contains(outer: str, inner: str) -> bool:
        return outer == "*" or outer == inner

    def contains(self, other: "Scope") -> bool:
        """True if `other` is a sub-scope of (i.e. more specific than) self."""
        return (
            self._field_contains(self.task, other.task)
            and self._field_contains(self.model, other.model)
            and self._field_contains(self.budget, other.budget)
            and self._field_contains(self.metric, other.metric)
        )

    def specificity(self) -> int:
        return sum(
            1 for v in (self.task, self.model, self.budget, self.metric) if v != "*"
        )

    def narrowed(self, **kwargs: str) -> "Scope":
        d = asdict(self)
        d.update({k: v for k, v in kwargs.items() if v is not None})
        return Scope(**d)


@dataclass
class Evidence:
    """One signed observation bearing on a claim."""

    episode_id: int
    scope: Scope
    positive: bool
    effect: float  # observed effect size (delta on target metric)
    cause_posterior: dict[str, float] = field(default_factory=dict)
    attributed_cause: Cause = Cause.NONE
    reliability: float = 1.0  # confidence of the attribution step
    artifact_hash: str = ""

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["scope"] = self.scope.key()
        d["attributed_cause"] = self.attributed_cause.value
        return d


@dataclass
class Claim:
    """A scoped, falsifiable proposition with signed evidence."""

    claim_id: str
    proposition: str  # e.g. "class_weight_balanced improves macro-F1"
    intervention: str  # the machine-readable handle for the proposition
    scope: Scope
    kappa: float = 0.5  # calibrated confidence the claim holds in `scope`
    e_pos: list[Evidence] = field(default_factory=list)
    e_neg: list[Evidence] = field(default_factory=list)
    provenance: list[str] = field(default_factory=list)
    retracted: bool = False
    born_episode: int = -1

    # ---- confidence -----------------------------------------------------
    def entropy(self) -> float:
        """Binary entropy of kappa. Maximal at kappa = 0.5 (an open question)."""
        p = min(max(self.kappa, 1e-6), 1 - 1e-6)
        return float(-(p * math.log2(p) + (1 - p) * math.log2(1 - p)))

    def n_refuting_scopes(self) -> int:
        return len({e.scope.key() for e in self.e_neg})

    def bayes_update(self, positive: bool, reliability: float) -> None:
        """Noisy-channel Bayesian update of kappa.

        `reliability` in [0.5, 1.0] is the probability the attribution step got
        the cause right. A low-reliability observation barely moves kappa --
        which is precisely the property that prevents lock-in.
        """
        r = min(max(reliability, 0.5), 0.999)
        prior = min(max(self.kappa, 1e-4), 1 - 1e-4)
        if positive:
            num = prior * r
            den = prior * r + (1 - prior) * (1 - r)
        else:
            num = prior * (1 - r)
            den = prior * (1 - r) + (1 - prior) * r
        self.kappa = float(num / max(den, 1e-9))

    def add_evidence(self, ev: Evidence) -> None:
        (self.e_pos if ev.positive else self.e_neg).append(ev)
        self.bayes_update(ev.positive, ev.reliability)

    def to_json(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "proposition": self.proposition,
            "intervention": self.intervention,
            "scope": self.scope.key(),
            "kappa": round(self.kappa, 4),
            "n_pos": len(self.e_pos),
            "n_neg": len(self.e_neg),
            "retracted": self.retracted,
            "born_episode": self.born_episode,
        }

    def render(self) -> str:
        """Compact natural-language form injected into agent prompts."""
        status = "RETRACTED" if self.retracted else f"kappa={self.kappa:.2f}"
        return (
            f"[{self.claim_id}] {self.proposition} | scope={self.scope.key()} "
            f"| {status} | support={len(self.e_pos)} refute={len(self.e_neg)}"
        )


@dataclass
class Hypothesis:
    """What the Researcher agent proposes for one episode."""

    intervention: str
    task: str
    rationale: str = ""
    budget: str = "md"
    metric: str = "primary"

    def scope(self, model: str) -> Scope:
        return Scope(
            task=self.task, model=model, budget=self.budget, metric=self.metric
        )

    def key(self) -> str:
        return f"{self.task}::{self.intervention}"


@dataclass
class ProbeResult:
    name: str
    fired: bool
    detail: str = ""
    cost: float = 0.0  # fraction of one full episode's compute
    evidence_value: float = 0.0
    # A probe is `skipped` when it is undefined for this episode, e.g. the
    # budget probe at the maximum allocation, where no CPT confound can
    # exist. A skipped probe contributes no likelihood term and costs nothing;
    # it is recorded so that "did not fire" and "could not run" stay distinct.
    skipped: bool = False


@dataclass
class ExperimentResult:
    """Outcome of actually running one hypothesis."""

    hypothesis: Hypothesis
    observed_effect: float
    baseline_metric: float
    treated_metric: float
    positive: bool
    cost: float = 1.0
    # ---- ground truth, used for evaluation only; never shown to the agent ----
    true_cause: Cause = Cause.NONE
    recoverable: bool = (
        False  # True if the hypothesis is true under SOME reachable scope
    )
    # The diagnostic vector extracted from the run's execution log (the free
    # first rung of the evidence ladder). Observable by the agent and the
    # attributor, unlike the ground-truth fields above.
    log_features: dict[str, bool] = field(default_factory=dict)
    fault_kind: str = ""  # ground-truth sub-cause; evaluation only

    def artifact_hash(self) -> str:
        blob = json.dumps(
            {
                "i": self.hypothesis.intervention,
                "t": self.hypothesis.task,
                "b": self.hypothesis.budget,
                "m": self.hypothesis.metric,
                "e": round(self.observed_effect, 6),
            },
            sort_keys=True,
        )
        digest = hashlib.new("sha1", blob.encode(), usedforsecurity=False)
        return digest.hexdigest()[:12]


@dataclass
class Episode:
    """One end-to-end autoresearch run."""

    episode_id: int
    hypothesis: Hypothesis
    result: ExperimentResult
    probes: list[ProbeResult] = field(default_factory=list)
    posterior: dict[str, float] = field(default_factory=dict)
    attributed_cause: Cause = Cause.NONE
    memory_writes: list[str] = field(default_factory=list)
    probe_cost: float = 0.0
    llm_calls: int = 0
    llm_tokens: int = 0

    def to_json(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "intervention": self.hypothesis.intervention,
            "task": self.hypothesis.task,
            "budget": self.hypothesis.budget,
            "metric": self.hypothesis.metric,
            "observed_effect": round(self.result.observed_effect, 6),
            "positive": self.result.positive,
            "true_cause": self.result.true_cause.value,
            "attributed_cause": self.attributed_cause.value,
            "recoverable": self.result.recoverable,
            "fault_kind": self.result.fault_kind,
            "posterior": {k: round(v, 4) for k, v in self.posterior.items()},
            # `probes` is the fired subset; `probes_selected` is every probe
            # the selector bought, fired or not, with what each was charged.
            "probes": [p.name for p in self.probes if p.fired],
            "probes_selected": [p.name for p in self.probes],
            "probe_costs": {p.name: round(p.cost, 4) for p in self.probes},
            "probe_cost": round(self.probe_cost, 4),
            "memory_writes": self.memory_writes,
            "llm_calls": self.llm_calls,
            "llm_tokens": self.llm_tokens,
        }


@dataclass
class RunRecord:
    """Everything produced by one (memory, model, seed) stream."""

    memory: str
    model: str
    suite: str
    seed: int
    episodes: list[Episode] = field(default_factory=list)
