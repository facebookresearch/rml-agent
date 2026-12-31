# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Evidence-aware memory and confirmed submission (§4.5).

The LLM reads the candidates as one record ranked by J_lambda, each line with its
posterior estimates, fresh-seed counts, collapse risks and verdict; never a single
run's accuracy alone. At least half of every proposal builds on a shortlist of the
best fully measured candidates that are neither falsified nor demoted, and a
re-prediction is shown the most similar measured programs. The test goes to the best
J among candidates confirmed at a fresh seed on every tested setting.
"""

from __future__ import annotations

import math
import re
import statistics
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .measurement import (
    Belief,
    Calibration,
    expected_score,
    mean_margin,
    p_above,
    Params,
    Score,
)
from .mlsbench_seam import feedback_digest
from .state import BASELINE_IDEA, fenced, Idea
from .verification import VerificationMixin

PROMOTE, HOLD, DEMOTE = "promote", "hold", "demote"
# A margin unlikely to be valid demotes: P(margin > delta) below THETA_DISC after at
# least NU clean runs at distinct seeds.
THETA_DISC = 0.2
NU = 2
# A setting whose posterior collapse probability reaches this demotes the program.
COLLAPSE_DEMOTE = 0.3

PROBE_BATCH = 8
"""Hypotheses per proposal."""
REFINE_SHARE = 0.5
"""At least this share of each proposal refines or combines the ``REFINE_TOP``
candidates of the shortlist, once there are any."""
REFINE_TOP = 3
"""Candidates the ``REFINE_SHARE`` quota may build on: the best by posterior score."""
REFINE_CODE_CHARS = 2500
EVIDENCE_CODE_CHARS = 1500
REPORT_TOP = 3
"""Top record entries whose posteriors the summary reports (``report_summary``)."""
RECORDS_PER_PREDICTION = 6

CODE_TOKEN_RE: re.Pattern[str] = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+\.?\d*")


def code_tokens(code: str) -> set[str]:
    return set(CODE_TOKEN_RE.findall(code or ""))


@dataclass(frozen=True)
class Verdict:
    tier: str
    cause: str
    p_valid: float
    """P(mean margin > delta)."""


def counted(
    beliefs: Mapping[str, Belief], count_settings: Collection[str] | None
) -> list[Belief]:
    """The beliefs run counts are taken over: those of ``count_settings``, or all."""
    return [
        b for s, b in beliefs.items() if count_settings is None or s in count_settings
    ]


def verdict(
    beliefs: Mapping[str, Belief],
    params: Params,
    count_settings: Collection[str] | None = None,
) -> Verdict:
    """PROMOTE once every setting has an honest clean run and the margin is more likely
    valid than not; DEMOTE on a likely collapse or on a margin unlikely to clear delta
    after NU clean seeds; HOLD otherwise (an exploration slot). The margin is over every
    setting of ``beliefs``; the runs and seeds are counted on ``count_settings`` alone
    when given (the settings a run can measure)."""
    mean, var = mean_margin(beliefs)
    p_valid = p_above(mean, var, params.delta)
    risky = [
        s for s, b in beliefs.items() if b.collapses and b.collapse >= COLLAPSE_DEMOTE
    ]
    if risky:
        worst = max(risky, key=lambda s: beliefs[s].collapse)
        b = beliefs[worst]
        return Verdict(
            DEMOTE,
            f"collapsed on {worst} in {b.collapses} of {b.runs} runs; P(collapse) "
            f"{b.collapse:.2f}; re-measure before reuse",
            p_valid,
        )
    clean_seeds = min((b.seeds for b in counted(beliefs, count_settings)), default=0)
    if p_valid < THETA_DISC and clean_seeds >= NU:
        return Verdict(
            DEMOTE,
            f"P(margin > {params.delta:.2f}) is {p_valid:.2f} after clean runs at "
            f"{clean_seeds} seeds per setting: the idea itself, not luck",
            p_valid,
        )
    if all(b.honest >= 1 for b in counted(beliefs, count_settings)) and p_valid >= 0.5:
        return Verdict(PROMOTE, "", p_valid)
    return Verdict(HOLD, "", p_valid)


def display_entry(
    beliefs: Mapping[str, Belief],
    anchors: Mapping[str, float],
    params: Params,
    score: Score,
    count_settings: Collection[str] | None = None,
) -> dict[str, Any]:
    """What one record line shows: the optimistic index (the number the list is ranked
    by), per-setting optimistic accuracies, honest run counts (on ``count_settings``
    when given), collapse risks and the verdict with its cause. The raw value of a run
    that selected is never shown on its own."""
    v = verdict(beliefs, params, count_settings)
    runs = counted(beliefs, count_settings)
    return {
        "optimistic": expected_score(beliefs, score, params.z),
        "posterior": expected_score(beliefs, score),
        "accuracy": {
            s: anchors[s] + b.mean + params.z * b.sd for s, b in beliefs.items()
        },
        "honest": min((b.honest for b in runs), default=0),
        "runs": min((b.runs for b in runs), default=0),
        "collapse": {s: b.collapse for s, b in beliefs.items()},
        "tier": v.tier,
        "cause": v.cause,
        "p_valid": v.p_valid,
    }


def display_text(entry: Mapping[str, Any], z: float) -> str:
    """One entry's line of the record."""
    accs = ", ".join(f"{s} {a:.2f}" for s, a in entry["accuracy"].items())
    risky = [f"{s} {p:.0%}" for s, p in entry["collapse"].items() if p >= 0.1]
    lead = (
        f"optimistic estimate of score {entry['optimistic']:.4f} (posterior mean "
        f"+ {z:g} SD per setting; accuracy {accs})"
    )
    parts = [
        lead,
        f"measured at {entry['honest']} fresh seed(s), {entry['runs']} run(s) in all",
    ]
    if risky:
        parts.append("chance the next run collapses: " + ", ".join(risky))
    if entry["tier"] == DEMOTE:
        parts.append("demoted: " + entry["cause"])
    elif entry["tier"] == HOLD and entry["honest"] == 0:
        parts.append("not yet confirmed")
    return "; ".join(parts)


def refine_quota_problem(reply: dict[str, Any], parents: set[str], quota: int) -> str:
    """Whether a proposal meets ``REFINE_SHARE``: ``quota`` hypotheses refining one of
    ``parents`` or combining two."""
    if quota <= 0:
        return ""
    built = sum(
        1
        for h in reply.get("hypotheses") or []
        if isinstance(h, dict)
        and str(h.get("action") or "") in ("refine", "combine")
        and set(map(str, h.get("parents") or [])) & parents
    )
    if built >= quota:
        return ""
    return (
        f"at least {quota} hypotheses must refine or combine the best candidates "
        f"({', '.join(sorted(parents))}); {built} do"
    )


class MemoryMixin(VerificationMixin):
    """What the LLM reads and builds on, and which candidate takes the test."""

    def display_rows(
        self, params: Params, probed: Sequence[Idea], cal: Calibration
    ) -> list[tuple[bool, float, Idea, dict[str, Any]]]:
        """The record's entries in display order: (listed last, sort key, candidate,
        its ``display_entry``), ranked by J_lambda, dead and demoted candidates last
        (§4.5, the record)."""
        anchors = {s: self.best[s] for s in self.scored}
        rows = []
        for idea in probed:
            entry = display_entry(
                self.evidence_beliefs(idea, cal),
                anchors,
                params,
                self.task_score,
                self.verify_settings(),
            )
            last = idea.status == "dead" or entry["tier"] == DEMOTE
            rows.append((last, -float(entry["optimistic"]), idea, entry))
        rows.sort(key=lambda r: (r[0], r[1]))
        return rows

    def evidence_display_block(self, show_top_code: bool = True) -> str:
        """The record (§4.5): the candidates in one list ranked by the optimistic index,
        labelled as such, with fresh-seed counts, collapse risks and the causes of
        demotions; dead and demoted candidates last; the top entry's program unless
        not ``show_top_code``."""
        params = self.evidence
        probed = [i for i in self.ideas if i.cells]
        if not probed:
            return "# Measurements so far\n\nNothing has been probed yet."
        rows = self.display_rows(params, probed, self.calibration())
        lines = []
        for _, _, idea, entry in rows:
            how = idea.action + (
                f" of {', '.join(idea.parents)}" if idea.parents else ""
            )
            if idea.status == "dead":
                body = "dead" + (
                    f"; output (tail): {feedback_digest(idea.feedback, 300)}"
                    if idea.feedback
                    else ""
                )
            else:
                body = display_text(entry, params.z)
            predicted = ", ".join(
                f"{s} {idea.predicted[s]:+.2f}"
                for s in self.scored
                if s in idea.predicted
            )
            unmeasured = [s for s in self.tested if s not in self.measured(idea)]
            variants = [i.idea_id for i in self.variant_siblings(idea)]
            lines.append(
                f"- {idea.idea_id} ({how}) [{idea.family or '-'}] {idea.title}: {body}"
                + (
                    f"; the same program as {', '.join(variants)} up to constants, "
                    "whose runs inform its estimate"
                    if variants
                    else ""
                )
                + (f"; you predicted {predicted}" if predicted else "")
                + (f"; not yet probed on {', '.join(unmeasured)}" if unmeasured else "")
                + f".\n  Mechanism: {idea.rationale or '-'}"
            )
        top = rows[0][2]
        code = top.code[:EVIDENCE_CODE_CHARS] + (
            "\n... [truncated]" if len(top.code) > EVIDENCE_CODE_CHARS else ""
        )
        intro = (
            "# Measurements so far, ranked by an optimistic estimate\n\n"
            "Each candidate's number is an optimistic estimate of its task score: the "
            f"posterior mean plus {params.z:g} posterior SDs on every setting, with its "
            "chance of a collapsed run priced in. Candidates measured at fewer fresh "
            "seeds get a larger allowance, so a high estimate on few runs marks one "
            "worth checking, not one established."
            if params.z > 0
            else "# Measurements so far, ranked by the posterior mean\n\n"
            "Each candidate's number is the posterior mean of its task score on every "
            "setting, with its chance of a collapsed run priced in."
        )
        return (
            intro + " The test goes to the best posterior mean among candidates "
            "confirmed at a fresh seed."
            + "\n\n"
            + "\n".join(lines)
            + (
                f"\n\nProgram of the top entry, {top.idea_id}:\n\n" + fenced(code)
                if show_top_code
                else ""
            )
        )

    def report_summary(self) -> dict[str, Any]:
        """What the run believes when it ends, for report calibration: per scored
        setting, the posterior accuracy of the submitted candidate and of the first
        ``REPORT_TOP`` live entries of the record, with the runs behind it."""
        params = self.evidence
        probed = [i for i in self.ideas if i.cells]
        if not probed:
            return {"submitted": None, "top": []}
        cal = self.calibration()
        ranked = [idea for _, _, idea, _ in self.display_rows(params, probed, cal)]
        # The measured baseline is ranked in the record but never verified or
        # submitted: it is not a program the run found.
        top = [
            idea
            for idea in ranked
            if idea.status != "dead" and idea.idea_id != BASELINE_IDEA
        ][:REPORT_TOP]
        chosen = next(
            (i for i in probed if i.idea_id == self.final.get("candidate")), None
        )
        return {
            "submitted": None
            if chosen is None
            else self.report_entry(params, chosen, cal),
            "top": [self.report_entry(params, i, cal) for i in top],
        }

    def report_entry(
        self, params: Params, idea: Idea, cal: Calibration
    ) -> dict[str, Any]:
        beliefs = self.evidence_beliefs(idea, cal)
        raw: dict[str, list[float]] = {}
        for c in idea.cells:
            if c.get("alive") and c.get("accuracy") is not None:
                raw.setdefault(c["setting"], []).append(float(c["accuracy"]))
        return {
            "idea": idea.idea_id,
            "confirmed": self.honest_everywhere(idea),
            "J": round(expected_score(beliefs, self.task_score), 4),
            "J_lambda": round(expected_score(beliefs, self.task_score, params.z), 4),
            "settings": {
                s: {
                    "accuracy": round(self.best[s] + b.mean, 4),
                    "sd": round(b.sd, 4),
                    "collapse": round(b.collapse, 4),
                    "runs": b.runs,
                    "fresh_seeds": b.honest,
                    "raw_mean": round(statistics.mean(raw[s]), 4) if s in raw else None,
                    "raw_runs": len(raw.get(s, [])),
                }
                for s, b in beliefs.items()
            },
        }

    def after_probe(self, idea: Idea) -> None:
        """A run that died makes its candidate dead; one more than two SDs under its
        prior falsifies the hypothesis (§4.5, the record)."""
        idea.effects = {
            c["setting"]: float(c["effect"]) for c in idea.cells if c.get("alive")
        }
        if any(not c.get("alive") for c in idea.cells):
            idea.status = "dead"
        elif any(float(c.get("surprise") or 0.0) < -2.0 for c in idea.cells):
            idea.status = "falsified"
        else:
            idea.status = "probed"

    def refine_parents(self) -> list[Idea]:
        """The shortlist (§4.5, what to build on): the ``REFINE_TOP`` best of
        ``parent_pool``."""
        return self.parent_pool()[:REFINE_TOP]

    def parent_pool(self) -> list[Idea]:
        """The candidates a refinement may build on: written, measured on every tested
        setting, no baseline, nothing dead, falsified or demoted; best J first."""
        cal = self.calibration()
        pool = [
            i
            for i in self.alive_candidates()
            if i.code
            and i.idea_id != BASELINE_IDEA
            and self.measured_everywhere(i)
            and i.status != "falsified"
        ]
        pool = [
            i
            for i in pool
            if verdict(
                self.evidence_beliefs(i, cal),
                self.params_now(),
                self.verify_settings(),
            ).tier
            != DEMOTE
        ]
        pool.sort(key=lambda i: self.choice_score(i, cal), reverse=True)
        return pool

    def refine_quota(self, parents: Sequence[Idea]) -> int:
        if not parents:
            return 0
        return max(1, math.ceil(REFINE_SHARE * PROBE_BATCH))

    def refine_block(self, parents: Sequence[Idea]) -> str:
        """The candidates the quota builds on: their measurements and programs."""
        if not parents:
            return ""
        quota = self.refine_quota(parents)
        lines = [
            "# The best candidates so far, by posterior score",
            "",
            f"At least {quota} of your hypotheses must refine one "
            "of these (`refine`, its id in `parents`) or combine two of them "
            "(`combine`): change what their measurements point to, one mechanism at "
            "a time, rather than a constant alone.",
        ]
        for idea in parents:
            code = idea.code[:REFINE_CODE_CHARS] + (
                "\n... [truncated]" if len(idea.code) > REFINE_CODE_CHARS else ""
            )
            lines += [
                "",
                f"## {idea.idea_id}: {idea.title}",
                self.parent_results(idea),
                "",
                fenced(code),
            ]
        return "\n".join(lines)

    def parent_results(self, parent: Idea) -> str:
        """Per setting: the clean runs' mean effect against the best baseline, at how
        many seeds, and the collapsed runs; the posterior score last."""
        cal = self.calibration()
        parts = []
        # ``tested`` already holds the held-out settings a probe runs.
        held_out = [s for s in self.held_out if s not in self.tested]
        for setting in [*self.tested, *held_out]:
            cells = [c for c in parent.cells if c["setting"] == setting]
            if not cells:
                if setting in self.held_out:
                    parts.append(f"{setting} (held out) not measured")
                continue
            clean = [
                float(c["effect"])
                for c in cells
                if c.get("alive") and float(c["effect"]) > self.collapse_effect
            ]
            seeds = len({int(c.get("seed", self.lab.seed)) for c in cells})
            text = f"{setting} " + (
                f"{statistics.mean(clean):+.2f}" if clean else "no clean run"
            )
            text += f" over {len(cells)} run(s) at {seeds} seed(s)"
            dead = len(cells) - len(clean)
            if dead:
                text += f", {dead} collapsed"
            floor = self.floor.get(setting, self.best.get(setting, 0.0))
            if clean and statistics.mean(clean) < floor - self.best.get(setting, 0.0):
                text += " (under the worst baseline: the setting scores 0)"
            parts.append(text)
        return (
            "measured (accuracy minus the best baseline's): "
            + "; ".join(parts)
            + "; posterior score "
            + f"{self.choice_score(parent, cal):.4f}"
        )

    def similar_records(self, idea: Idea, code: str = "") -> list[dict[str, Any]]:
        """The ``RECORDS_PER_PREDICTION`` measured programs of this run whose code
        tokens overlap ``code`` most, for a re-prediction."""
        mine = code_tokens(code or idea.code)
        pool: list[dict[str, Any]] = [
            {
                "title": f"{i.idea_id} (this run) {i.title}",
                "code": i.code,
                "runs": self.run_summary(i),
            }
            for i in self.ideas
            if i is not idea and i.cells and i.code
        ]

        def overlap(record: Mapping[str, Any]) -> float:
            theirs = code_tokens(str(record.get("code") or ""))
            return len(mine & theirs) / len(mine | theirs) if mine | theirs else 0.0

        return sorted(pool, key=overlap, reverse=True)[:RECORDS_PER_PREDICTION]

    def run_summary(self, idea: Idea) -> dict[str, tuple[list[float], int]]:
        """Per setting in the order first run, ``idea``'s clean accuracies and how many
        of its runs there collapsed or produced nothing."""
        out: dict[str, tuple[list[float], int]] = {}
        for c in idea.cells:
            clean, collapsed = out.get(c["setting"], ([], 0))
            if c.get("alive") and float(c["effect"]) > self.collapse_effect:
                clean = [*clean, self.best[c["setting"]] + float(c["effect"])]
            else:
                collapsed += 1
            out[c["setting"]] = (clean, collapsed)
        return out

    @staticmethod
    def measured_text(record: Mapping[str, Any]) -> str:
        """What a re-prediction shows a measured program measured (``run_summary``):
        each setting's clean mean, run count and collapses."""
        parts = []
        for s, (clean, collapsed) in record["runs"].items():
            text = (
                f"{s} {statistics.mean(clean):.2f} (mean of {len(clean)} run(s)"
                if clean
                else f"{s} no clean run ("
            )
            if collapsed:
                text += f"{', ' if clean else ''}{collapsed} collapsed"
            parts.append(text + ")")
        return "; ".join(parts)

    def evidence_choice(self) -> Idea | None:
        """The test's candidate (§4.5, submission): after spending what is left of the
        verification budget, the best J among the candidates confirmed at a fresh seed
        on every tested setting. A better one that is not confirmed gets a verification
        run if the budget pays for it, else is passed over: a run that selected a
        program is never enough to submit it."""
        if any(self.measured_everywhere(i) for i in self.alive_candidates()):
            self.verify(math.inf)
        passed: set[str] = set()
        while True:
            cal = self.calibration()
            done = [
                i
                for i in self.alive_candidates()
                if self.measured_everywhere(i) and i.idea_id not in passed
            ]
            ranked = sorted(done, key=lambda i: self.choice_score(i, cal), reverse=True)
            cost = sum(self.probe_cost(s) for s in self.verify_settings())
            for idea in ranked:
                if not self.submittable(idea):
                    continue
                if self.honest_everywhere(idea):
                    return idea
                if cost <= self.budget_left() and self.run_verification(idea):
                    self.save()
                    break
                passed.add(idea.idea_id)
            else:
                return None

    def submittable(self, idea: Idea) -> bool:
        """Under the benchmark's novelty rule the measured strongest baseline is a
        reference, not a submission."""
        return idea.idea_id != BASELINE_IDEA

    def novel_fallback(self, cal: Calibration) -> Idea | None:
        """When the choice found nothing: the written candidate of this run with the
        best J, those measured on every tested setting first."""
        written = sorted(
            (i for i in self.alive_candidates() if i.code),
            key=lambda i: (self.measured_everywhere(i), self.choice_score(i, cal)),
            reverse=True,
        )
        return next((i for i in written if self.submittable(i)), None)

    def final_pick(self) -> tuple[Idea, str]:
        """(the final candidate, its program), ``self.final`` describing the choice: the
        confirmed candidate ``evidence_choice`` takes; with none, the best written
        candidate of this run (``novel_fallback``); with none written, the starting
        program. The measured baseline is never submitted."""
        done = [i for i in self.alive_candidates() if self.measured_everywhere(i)]
        best = self.evidence_choice()
        cal = self.calibration()
        if best is None:
            best = self.novel_fallback(cal)
        reason = ""
        if best is not None:
            final, code = best, best.code
        else:
            reason = (
                "no candidate was confirmed at a fresh seed on every tested setting"
                if done
                else "no candidate was probed on every visible setting"
            )
            final = self.new_idea(
                {
                    "title": "the starting program",
                    "rationale": "no candidate of this run was written: " + reason,
                }
            )
            final.idea_id = "starting_program"
            self.ideas.append(final)
            code = self.context.program
        self.final = {
            "idea": final.idea_id,
            "candidate": None if best is None else best.idea_id,
            "posterior_score": None
            if best is None
            else round(self.mean_score(best, cal), 4),
            "choice_score": None
            if best is None
            else round(self.choice_score(best, cal), 4),
            "reference_score": round(self.baseline_score(cal), 4),
            "guard": reason,
        }
        return final, code
