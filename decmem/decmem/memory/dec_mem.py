# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""DEC-MEM: attribution-conditioned memory writing.

This is the paper's contribution. It is a *write policy*, not a store and not a
probe: the store comes from AutoGuide/Kumiho, the probes follow DoVer's
intervention-and-replay pattern, and the ideation retriever is a standard BED
acquisition. What is new is that the three are connected -- the posterior over
the latent cause of a negative outcome decides which store mutation happens
(paper Section 4.3):

    P(z=HNS) dominant        -> procedural note only; belief untouched
    P(z=CPT|MSN) dominant    -> scope narrowing; claim survives elsewhere
    P(z=HYP) dominant        -> refutation with a reliability-weighted update

Retrieval mixes settled claims with frontier claims and unexplored scope
cells (paper Section 4.4).
"""

from __future__ import annotations

from typing import Optional, Sequence

from ..retrieval.retrievers import (
    FrontierConfig,
    FrontierRetriever,
    SimilarityRetriever,
)
from ..store.claim_store import ClaimStore, StoreConfig
from ..types import Cause, Episode, Scope
from .base import BaseMemory


class DecMem(BaseMemory):
    name = "decmem"

    def __init__(
        self,
        store_cfg: Optional[StoreConfig] = None,
        frontier: Optional[FrontierRetriever] = None,
        similarity: Optional[SimilarityRetriever] = None,
        all_interventions: Optional[Sequence[str]] = None,
        n_context: int = 10,
        **kw,
    ) -> None:  # noqa: ANN003
        super().__init__(**kw)
        self.store = ClaimStore(store_cfg or StoreConfig())
        self.frontier = frontier or FrontierRetriever()
        self.similarity = similarity or SimilarityRetriever()
        self.all_interventions = list(all_interventions or [])
        self.n_context = n_context

    # ---- write -----------------------------------------------------------
    def write(self, ep: Episode) -> list[str]:
        self.n_writes += 1
        hyp = ep.hypothesis
        scope = Scope(task=hyp.task, budget=hyp.budget, metric=hyp.metric)
        proposition = f"{hyp.intervention} improves {hyp.metric} on {hyp.task}"

        posterior = (
            {Cause(k): v for k, v in ep.posterior.items()} if ep.posterior else {}
        )

        reliability = max(posterior.values()) if posterior else 0.5
        reliability = min(0.95, max(0.5, 0.5 + (reliability - 0.25) * 0.6))

        log = self.store.apply_attributed_evidence(
            intervention=hyp.intervention,
            proposition=proposition,
            scope=scope,
            positive=ep.result.positive,
            effect=ep.result.observed_effect,
            posterior=posterior,
            reliability=reliability,
            episode_id=ep.episode_id,
            artifact_hash=ep.result.artifact_hash(),
        )
        return log

    # ---- read ------------------------------------------------------------
    def allows(self, intervention: str, scope: Scope) -> bool:
        return self.store.proposable(intervention, scope)

    def context(self, task: str, candidates: Sequence[str]) -> str:
        parts: list[str] = []

        settled = self.similarity.retrieve(
            self.store, task, task, k=self.n_context // 2
        )
        if settled:
            parts.append("ESTABLISHED CLAIMS (high or low confidence):")
            parts.extend(f"  - {c.render()}" for c in settled)

        open_q = self.frontier.retrieve(self.store, task, task, k=self.n_context // 2)
        if open_q:
            parts.append("OPEN QUESTIONS (maximally uncertain, least explored):")
            parts.extend(f"  - {c.render()}" for c in open_q)
        block = self.frontier.frontier_block(
            self.store, task, self.all_interventions or list(candidates)
        )
        parts.append("UNEXPLORED SCOPE CELLS (no evidence at all):")
        parts.append(block)

        if self.store.procedural:
            parts.append("PROCEDURAL NOTES (harness failures, not refutations):")
            parts.extend(f"  - {p}" for p in self.store.procedural[-4:])

        return "\n".join(parts) if parts else "(memory empty)"

    def stats(self) -> dict:
        d = super().stats()
        d.update(self.store.stats())
        return d


def build_decmem(
    all_interventions: Optional[Sequence[str]] = None,
    theta: float = 0.20,
    k_scopes: int = 2,
    lam: float = 1.0,
    n_context: int = 10,
) -> DecMem:
    """DEC-MEM with the paper's hyperparameters unless overridden.

    theta is the discard confidence threshold, k_scopes the number of distinct
    refuting scopes required to discard (nu), lam the frontier exponent and
    n_context the retrieval budget B.
    """
    return DecMem(
        store_cfg=StoreConfig(theta=theta, k_scopes=k_scopes),
        frontier=FrontierRetriever(FrontierConfig(lam=lam)),
        all_interventions=all_interventions,
        n_context=n_context,
    )
