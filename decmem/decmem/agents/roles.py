# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Agent roles of the controlled R&D loop.

  ResearcherAgent  proposes the next hypothesis given the memory context
  EngineerAgent    picks the experimental configuration (budget, metric)

The memory update is not a separate LLM role: it is the memory's `write()`.

All prompts are deliberately short and structured: smaller open-weight models
often produce unparseable output for long free-form prompts. With no LLM
(`llm=None`) the Researcher picks a seeded random candidate and the Engineer
uses the default budget and the primary metric.
"""

from __future__ import annotations

import random
from typing import Optional, Sequence

from ..llm import OllamaLLM
from ..types import Hypothesis

RESEARCHER_SYSTEM = (
    "You are the Researcher Agent in an autonomous ML research system. "
    "You choose which single intervention to test next in order to maximise "
    "cumulative discovery across many experiments. Prefer directions whose "
    "outcome is genuinely uncertain over directions already settled. "
    "Always answer with a single JSON object and nothing else."
)

ENGINEER_SYSTEM = (
    "You are the Engineer Agent in an autonomous ML research system. "
    "You choose the compute budget and evaluation metric for one experiment. "
    "Always answer with a single JSON object and nothing else."
)


class ResearcherAgent:
    def __init__(self, llm: Optional[OllamaLLM], seed: int = 0) -> None:
        self.llm = llm
        self.rng = random.Random(seed)

    def propose(
        self,
        task: str,
        candidates: Sequence[str],
        memory_context: str,
        episode_id: int,
    ) -> Hypothesis:
        allowed = list(candidates)
        if not allowed:
            raise ValueError("no candidate interventions available")
        if self.llm is None:
            return Hypothesis(
                intervention=self.rng.choice(allowed),
                task=task,
                rationale="random baseline",
            )

        prompt = (
            f"TASK: {task}\n"
            f"EPISODE: {episode_id}\n\n"
            f"MEMORY OF PRIOR EPISODES:\n{memory_context}\n\n"
            f"CANDIDATES: {list(allowed)}\n\n"
            "Choose exactly one intervention from CANDIDATES to test next. "
            "Do not choose something the memory shows is already settled unless "
            "you have a specific reason to re-test it under different conditions.\n"
            'Answer JSON: {"intervention": "<one of CANDIDATES>", "rationale": "<one sentence>"}'
        )
        out = self.llm.generate_json(
            prompt, system=RESEARCHER_SYSTEM, default={"intervention": allowed[0]}
        )
        choice = str(out.get("intervention", "")).strip()
        if choice not in allowed:
            # tolerate near-misses from small models
            low = {c.lower(): c for c in allowed}
            choice = low.get(choice.lower(), self.rng.choice(allowed))
        return Hypothesis(
            intervention=choice,
            task=task,
            rationale=str(out.get("rationale", ""))[:240],
        )


class EngineerAgent:
    def __init__(
        self, llm: Optional[OllamaLLM], seed: int = 0, default_budget: str = "sm"
    ) -> None:
        self.llm = llm
        self.rng = random.Random(seed + 1)
        self.default_budget = default_budget

    def configure(self, hyp: Hypothesis, memory_context: str) -> Hypothesis:
        if self.llm is None:
            hyp.budget = self.default_budget
            hyp.metric = "primary"
            return hyp

        prompt = (
            f"EXPERIMENT: test '{hyp.intervention}' on task '{hyp.task}'.\n"
            f"RATIONALE: {hyp.rationale}\n\n"
            f"RELEVANT MEMORY:\n{memory_context}\n\n"
            "Choose a compute budget and an evaluation metric.\n"
            "budget: one of xs (0.25x), sm (0.5x), md (1x), lg (2x). "
            "Larger budgets cost proportionally more; you have a finite total.\n"
            "metric: 'primary' or 'secondary'.\n"
            'Answer JSON: {"budget": "...", "metric": "..."}'
        )
        out = self.llm.generate_json(
            prompt,
            system=ENGINEER_SYSTEM,
            default={"budget": self.default_budget, "metric": "primary"},
        )
        b = str(out.get("budget", self.default_budget)).lower().strip()
        m = str(out.get("metric", "primary")).lower().strip()
        hyp.budget = b if b in ("xs", "sm", "md", "lg") else self.default_budget
        hyp.metric = m if m in ("primary", "secondary") else "primary"
        return hyp
