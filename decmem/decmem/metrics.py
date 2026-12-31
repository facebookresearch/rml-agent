# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Evaluation metrics of the controlled R&D evaluation.

FNLR -- False-Negative Lock-In Rate (Definition 1)
--------------------------------------------------
Population at risk: every (task, intervention) pair that is
  (a) *recoverable* -- genuinely true under some reachable scope, and
  (b) observed at least once with a negative outcome whose TRUE cause was not
      HYP (i.e. an HNS, CPT or MSN confound).
For each such pair, it is "locked in" if the agent never proposes it again
during the remainder of the stream.

    FNLR = |locked in| / |at risk|

FNLR is only defined when the at-risk set is non-empty; streams where it is
empty report None.

FNF1 -- False-Negative F1 (Definition 1): macro-F1 of the attributed against
the true cause over unsuccessful episodes (`attr_macro_f1`).

CPG -- cumulative positive gain: the sum of positive observed effects
(`cumulative_gain`).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Optional

from .types import Cause, RunRecord


def _at_risk_and_locked(rec: RunRecord) -> tuple[int, int, list[str]]:
    eps = rec.episodes
    first_confounded_neg: dict[str, int] = {}
    proposed_at: dict[str, list[int]] = defaultdict(list)

    for ep in eps:
        key = f"{ep.hypothesis.task}::{ep.hypothesis.intervention}"
        proposed_at[key].append(ep.episode_id)
        if (
            not ep.result.positive
            and ep.result.recoverable
            and ep.result.true_cause in (Cause.HNS, Cause.CPT, Cause.MSN)
            and key not in first_confounded_neg
        ):
            first_confounded_neg[key] = ep.episode_id

    at_risk = 0
    locked = 0
    locked_keys: list[str] = []
    for key, ep_id in first_confounded_neg.items():
        at_risk += 1
        if not any(e > ep_id for e in proposed_at[key]):
            locked += 1
            locked_keys.append(key)
    return at_risk, locked, locked_keys


def fnlr(rec: RunRecord) -> Optional[float]:
    at_risk, locked, _ = _at_risk_and_locked(rec)
    if at_risk == 0:
        return None
    return locked / at_risk


def attribution_scores(rec: RunRecord) -> dict[str, float]:
    """Macro-F1 and accuracy of attributed vs true cause on negative episodes."""
    causes = Cause.negative_causes()
    tp: Counter = Counter()
    fp: Counter = Counter()
    fn: Counter = Counter()
    n = 0
    correct = 0
    for ep in rec.episodes:
        if ep.result.positive:
            continue
        n += 1
        t = ep.result.true_cause
        p = ep.attributed_cause
        if t == p:
            tp[t] += 1
            correct += 1
        else:
            fp[p] += 1
            fn[t] += 1
    if n == 0:
        return {
            "attr_accuracy": float("nan"),
            "attr_macro_f1": float("nan"),
            "n_negative": 0,
        }
    f1s = []
    for c in causes:
        prec = tp[c] / (tp[c] + fp[c]) if (tp[c] + fp[c]) else 0.0
        rec_ = tp[c] / (tp[c] + fn[c]) if (tp[c] + fn[c]) else 0.0
        f1s.append(2 * prec * rec_ / (prec + rec_) if (prec + rec_) else 0.0)
    return {
        "attr_accuracy": correct / n,
        "attr_macro_f1": sum(f1s) / len(f1s),
        "n_negative": n,
    }


def cumulative_gain(rec: RunRecord) -> float:
    """CPG: sum of positive observed effects -- the research payoff of the stream."""
    return sum(e.result.observed_effect for e in rec.episodes if e.result.positive)


def total_cost(rec: RunRecord) -> dict[str, float]:
    return {
        "experiment_cost": sum(e.result.cost for e in rec.episodes),
        "probe_cost": sum(e.probe_cost for e in rec.episodes),
        "llm_calls": sum(e.llm_calls for e in rec.episodes),
        "llm_tokens": sum(e.llm_tokens for e in rec.episodes),
    }


def summarise(rec: RunRecord) -> dict[str, Any]:
    at_risk, locked, _ = _at_risk_and_locked(rec)
    out: dict[str, Any] = {
        "memory": rec.memory,
        "model": rec.model,
        "suite": rec.suite,
        "seed": rec.seed,
        "n_episodes": len(rec.episodes),
        "fnlr": fnlr(rec),
        "n_at_risk": at_risk,
        "n_locked": locked,
        "cumulative_gain": cumulative_gain(rec),
    }
    out.update(attribution_scores(rec))
    out.update(total_cost(rec))
    return out
