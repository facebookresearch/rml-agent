# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The episode loop: one autoresearch stream over N episodes.

Per episode:
  1. Researcher proposes a hypothesis, seeing only what the memory shows it and
     only the interventions the memory still `allows`.
  2. Engineer configures budget and metric.
  3. Environment runs the experiment.
  4. If the outcome is negative, the attributor produces P(z | tau, probes).
  5. The memory consumes the episode.
"""

from __future__ import annotations

from typing import Optional

from tqdm import tqdm

from ..attribution.attributor import Attributor
from ..llm import OllamaLLM
from ..memory.base import BaseMemory
from ..tasks.environment import ResearchEnv
from ..types import Cause, Episode, RunRecord, Scope
from .roles import EngineerAgent, ResearcherAgent


def run_stream(
    env: ResearchEnv,
    memory: BaseMemory,
    attributor: Attributor,
    researcher: ResearcherAgent,
    engineer: EngineerAgent,
    n_episodes: int,
    memory_name: str,
    model_name: str,
    seed: int = 0,
    llm: Optional[OllamaLLM] = None,
    progress: bool = True,
) -> RunRecord:
    tasks = env.tasks
    rec = RunRecord(memory=memory_name, model=model_name, suite=env.suite, seed=seed)

    it = range(n_episodes)
    if progress:
        it = tqdm(
            it, desc=f"{memory_name}/{model_name}/{env.suite}/s{seed}", leave=False
        )

    for ep_id in it:
        task = tasks[ep_id % len(tasks)]
        all_cands = env.candidate_interventions(task)

        scope_probe = Scope(task=task)
        allowed = [c for c in all_cands if memory.allows(c, scope_probe)]
        if not allowed:
            # total lock-out: the stream can no longer make progress on this task
            allowed = all_cands[:1]

        ctx = memory.context(task, all_cands)
        calls_before = llm.n_calls if llm else 0
        toks_before = llm.n_tokens if llm else 0

        hyp = researcher.propose(task, allowed, ctx, ep_id)
        hyp = engineer.configure(hyp, ctx)

        result = env.run(hyp, ep_id)

        posterior_d: dict[str, float] = {}
        probes = []
        probe_cost = 0.0
        attributed = Cause.NONE
        if not result.positive:
            post, probes, probe_cost = attributor.attribute(hyp, result, ep_id)
            posterior_d = post.as_dict()
            attributed = post.argmax()

        ep = Episode(
            episode_id=ep_id,
            hypothesis=hyp,
            result=result,
            probes=probes,
            posterior=posterior_d,
            attributed_cause=attributed,
            probe_cost=probe_cost,
            llm_calls=(llm.n_calls - calls_before) if llm else 0,
            llm_tokens=(llm.n_tokens - toks_before) if llm else 0,
        )
        ep.memory_writes = memory.write(ep)
        rec.episodes.append(ep)

    return rec
