# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Retrieval objectives (paper Section 4.4).

  SimilarityRetriever -- argmax sim(q, m): exploitation of settled claims.
  FrontierRetriever   -- argmax H(kappa) * d(m, explored) * rho(m). A standard
                         Bayesian-experimental-design acquisition (cf. BED-LLM,
                         ICLR 2026; Piriyakulkij et al., NeurIPS 2024), used as
                         a retrieval objective over a persistent cross-episode
                         store of executed outcomes.

The frontier block ("scope cells with zero evidence") is emitted by
`FrontierRetriever.frontier_block`, which is what lets the store report its own
holes rather than only its contents.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Optional, Sequence

from ..store.claim_store import ClaimStore
from ..types import BUDGET_ORDER, Claim


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def _cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    common = set(a) & set(b)
    num = sum(a[t] * b[t] for t in common)
    da = math.sqrt(sum(v * v for v in a.values()))
    db = math.sqrt(sum(v * v for v in b.values()))
    return num / (da * db) if da and db else 0.0


class SimilarityRetriever:
    """Lexical-cosine retrieval. Deliberately model-free, so retrieval quality
    does not depend on an embedding model."""

    name = "similarity"

    def retrieve(
        self, store: ClaimStore, query: str, task: str, k: int = 8
    ) -> list[Claim]:
        q = Counter(_tokens(query + " " + task))
        scored = []
        for c in store.live():
            d = Counter(
                _tokens(c.proposition + " " + c.intervention + " " + c.scope.task)
            )
            scored.append((_cosine(q, d), c))
        scored.sort(key=lambda kv: -kv[0])
        return [c for _, c in scored[:k]]


@dataclass
class FrontierConfig:
    lam: float = 1.0  # exponent on the coverage-distance term


class FrontierRetriever:
    """Uncertainty- and coverage-driven retrieval for the ideation phase."""

    name = "frontier"

    def __init__(self, cfg: Optional[FrontierConfig] = None) -> None:
        self.cfg = cfg or FrontierConfig()

    def _coverage_distance(self, c: Claim, store: ClaimStore) -> float:
        """1 / (1 + evidence already gathered on this intervention/task)."""
        n = sum(
            len(x.e_pos) + len(x.e_neg)
            for x in store.all_for(c.intervention)
            if x.scope.task == c.scope.task
        )
        return 1.0 / (1.0 + n)

    @staticmethod
    def _feasibility(c: Claim) -> float:
        """Cheap proxy: broader scopes are cheaper to test."""
        return 1.0 / (1.0 + 0.25 * c.scope.specificity())

    def score(self, c: Claim, store: ClaimStore) -> float:
        s = 1.0
        s *= max(c.entropy(), 1e-3)
        s *= self._coverage_distance(c, store) ** self.cfg.lam
        s *= self._feasibility(c)
        return s

    def retrieve(
        self, store: ClaimStore, query: str, task: str, k: int = 8
    ) -> list[Claim]:
        cands = [c for c in store.live() if c.scope.task in (task, "*")]
        cands.sort(key=lambda c: -self.score(c, store))
        return cands[:k]

    def frontier_block(
        self,
        store: ClaimStore,
        task: str,
        all_interventions: Sequence[str],
        metrics: Sequence[str] = ("primary", "secondary"),
        limit: int = 10,
    ) -> str:
        """Serialise scope cells with ZERO evidence, verbatim, into the prompt.

        This is the component that retrieves on the *absence* of evidence.
        """
        seen: set[tuple[str, str, str]] = set()
        for c in store.claims.values():
            if c.scope.task != task:
                continue
            for e in c.e_pos + c.e_neg:
                seen.add((c.intervention, e.scope.budget, e.scope.metric))

        holes: list[str] = []
        for interv in all_interventions:
            for b in BUDGET_ORDER:
                for m in metrics:
                    if (interv, b, m) not in seen:
                        holes.append(f"{interv} @ budget={b}, metric={m}")
        if not holes:
            return "(no unexplored scope cells remain)"
        head = holes[:limit]
        more = len(holes) - len(head)
        block = "\n".join(f"  - {h}" for h in head)
        if more > 0:
            block += f"\n  ... and {more} further unexplored cells"
        return block
