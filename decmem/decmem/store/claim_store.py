# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Scoped claim store with attribution-conditioned revision.

The data structure follows AutoGuide (context-conditional knowledge, NeurIPS
2024) and Kumiho (versioned belief revision, arXiv:2603.17244). We claim no
novelty for it. What is new is `apply_attributed_evidence`, which routes a
negative observation to one of three *different* store mutations depending on
the posterior over its cause (paper Section 4.3):

    HNS        -> no belief change at all (procedural note only)
    CPT / MSN  -> scope narrowing: the claim survives outside the refuted level
    HYP        -> ordinary refutation with a Bayesian confidence update

and `retract_if_dead`, which enforces the two-condition discard rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..types import Cause, Claim, Evidence, Scope


@dataclass
class StoreConfig:
    theta: float = 0.20  # retraction confidence threshold
    k_scopes: int = 2  # independent refuting scopes required to retract (nu)
    kappa_init: float = 0.5


class ClaimStore:
    def __init__(self, cfg: Optional[StoreConfig] = None) -> None:
        self.cfg = cfg or StoreConfig()
        self.claims: dict[str, Claim] = {}
        self.procedural: list[str] = []
        self._next_id = 0

    # ---- construction ----------------------------------------------------
    def _mint(self) -> str:
        self._next_id += 1
        return f"c{self._next_id:04d}"

    def ensure(
        self, intervention: str, scope: Scope, proposition: str, episode_id: int
    ) -> Claim:
        """Get the claim covering `scope`, creating it at task granularity if absent."""
        found = self.lookup(intervention, scope)
        if found is not None:
            return found
        c = Claim(
            claim_id=self._mint(),
            proposition=proposition,
            intervention=intervention,
            scope=Scope(task=scope.task),  # born broad; narrowed by evidence
            kappa=self.cfg.kappa_init,
            born_episode=episode_id,
        )
        self.claims[c.claim_id] = c
        return c

    def lookup(self, intervention: str, scope: Scope) -> Optional[Claim]:
        """Most specific live claim whose scope contains `scope`."""
        cands = [
            c
            for c in self.claims.values()
            if c.intervention == intervention
            and not c.retracted
            and c.scope.contains(scope)
        ]
        if not cands:
            return None
        return max(cands, key=lambda c: c.scope.specificity())

    def all_for(self, intervention: str) -> list[Claim]:
        return [c for c in self.claims.values() if c.intervention == intervention]

    def live(self) -> list[Claim]:
        return [c for c in self.claims.values() if not c.retracted]

    # ---- the routed write ------------------------------------------------
    def apply_attributed_evidence(
        self,
        intervention: str,
        proposition: str,
        scope: Scope,
        positive: bool,
        effect: float,
        posterior: dict[Cause, float],
        reliability: float,
        episode_id: int,
        artifact_hash: str = "",
    ) -> list[str]:
        """Route one observation into the store. Returns a log of what changed."""
        log: list[str] = []
        claim = self.ensure(intervention, scope, proposition, episode_id)
        cause = (
            max(posterior.items(), key=lambda kv: kv[1])[0] if posterior else Cause.HYP
        )

        ev = Evidence(
            episode_id=episode_id,
            scope=scope,
            positive=positive,
            effect=effect,
            cause_posterior={k.value: v for k, v in posterior.items()},
            attributed_cause=cause,
            reliability=reliability,
            artifact_hash=artifact_hash,
        )

        if positive:
            claim.add_evidence(ev)
            log.append(f"support:{claim.claim_id}")
            return log

        # ---- negative outcome: route on the attributed cause -------------
        if cause == Cause.HNS:
            # The experiment never tested the hypothesis. Belief must not move.
            self.procedural.append(
                f"[ep{episode_id}] harness failure while testing "
                f"'{intervention}' on {scope.task}: verify the control before "
                "trusting a negative result here."
            )
            claim.provenance.append(f"ep{episode_id}:hns-skipped")
            log.append(f"procedural_only:{claim.claim_id}")
            return log

        if cause in (Cause.CPT, Cause.MSN):
            dim = "budget" if cause == Cause.CPT else "metric"
            refuted_level = scope.budget if cause == Cause.CPT else scope.metric
            # 1. a narrow, refuted child
            child = Claim(
                claim_id=self._mint(),
                proposition=proposition,
                intervention=intervention,
                scope=claim.scope.narrowed(**{dim: refuted_level}),
                kappa=max(0.05, claim.kappa * 0.35),
                born_episode=episode_id,
                provenance=[f"split-from:{claim.claim_id}:{cause.value}"],
            )
            child.add_evidence(ev)
            self.claims[child.claim_id] = child
            # 2. the parent survives, restricted to the complementary levels
            claim.provenance.append(f"ep{episode_id}:narrowed-by-{cause.value}")
            log.append(
                f"scope_split:{claim.claim_id}->{child.claim_id}:{dim}={refuted_level}"
            )
            if self.retract_if_dead(child):
                log.append(f"retract:{child.claim_id}")
            return log

        # cause == HYP: ordinary refutation
        claim.add_evidence(ev)
        log.append(f"refute:{claim.claim_id}")
        if self.retract_if_dead(claim):
            log.append(f"retract:{claim.claim_id}")
        return log

    def retract_if_dead(self, claim: Claim) -> bool:
        """Two-condition discard rule: low confidence AND enough refuting scopes."""
        if claim.retracted:
            return True
        if (
            claim.kappa < self.cfg.theta
            and claim.n_refuting_scopes() >= self.cfg.k_scopes
        ):
            claim.retracted = True
            return True
        return False

    # ---- views used by retrieval and by the agent prompts ----------------
    def proposable(self, intervention: str, scope: Scope) -> bool:
        """Would the store still allow proposing this intervention in this scope?

        An intervention is locked out when every claim covering the scope is
        retracted.
        """
        rel = [
            c
            for c in self.claims.values()
            if c.intervention == intervention and c.scope.contains(scope)
        ]
        if not rel:
            return True
        return any(not c.retracted for c in rel)

    def stats(self) -> dict[str, float]:
        live = self.live()
        return {
            "n_claims": len(self.claims),
            "n_live": len(live),
            "n_retracted": len(self.claims) - len(live),
            "mean_kappa": (sum(c.kappa for c in live) / len(live)) if live else 0.0,
            "n_procedural": len(self.procedural),
        }
