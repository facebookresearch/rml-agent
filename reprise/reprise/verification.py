# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Value-of-information verification (§4.4).

A free training slot starts the run worth most per GPU-second: an exploration probe,
valued by the expected improvement of its candidate's task score and priced at the
cost of finishing the candidate, or a verification bundle that re-measures a fully
measured candidate on every tested setting at a fresh seed, valued by its knowledge
gradient times its imitation weight. Verification has its own share of the budget,
bundles are held back for the final checks, and verification pauses while the
posterior leader is settled.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence

from .measurement import (
    Belief,
    Calibration,
    expected_score,
    HONEST,
    mean_margin,
    MeasurementMixin,
    MIN_SD,
    normal_cdf,
    normal_pdf,
    p_above,
    Params,
    Score,
    SettingParams,
)
from .state import BASELINE_IDEA, Idea

VERIFY_SHARE = 0.25
"""The share of the GPU budget for fresh-seed verification runs."""
VERIFY_MIN_PASSES = 2
"""The verification budget pays at least this many runs on every tested setting."""
VERIFY_RESERVE_TOP = 1
"""Verifications that go to the top record entry while it is unconfirmed."""
VERIFY_RESERVE_FINAL = 4
"""Fresh-seed runs on every tested setting that exploration holds back for the
submission, which verifies the best unconfirmed candidates with them (§4.5)."""
VERIFY_SEED = 5100
"""First seed of verification runs; each program runs each seed once. Re-training a
submission to evaluate it should use seeds apart from these."""
VERIFY_MIN_GAIN = 1e-3
"""Weighted knowledge gradient, in score units, below which no verification is run."""
MIN_IMPROVEMENT = 1e-4
"""Expected improvement in visible score below which nothing is worth a probe."""
SAMPLES = 400


def kg_factor(z: float) -> float:
    """f(z) = z Phi(z) + phi(z) of the knowledge gradient (Frazier et al. 2008)."""
    return z * normal_cdf(z) + normal_pdf(z)


def score_sensitivity(
    beliefs: Mapping[str, Belief], setting: str, score: Score, step: float = 0.25
) -> float:
    """d score / d margin on ``setting`` at the posterior means."""
    means = {s: b.mean for s, b in beliefs.items()}
    hi = score({**means, setting: means[setting] + step})
    lo = score({**means, setting: means[setting] - step})
    return (hi - lo) / (2 * step)


def probe_kg(
    beliefs: Mapping[str, Belief],
    setting: str,
    sp: SettingParams,
    score: Score,
    best_other: float,
) -> float:
    """Knowledge gradient of one more honest run on ``setting`` (Eq. kg): how much the
    expected score of the better of this program and the best alternative rises, in
    score units, under a normal approximation through the score's local slope."""
    b = beliefs[setting]
    noise2 = max(sp.sigma_new, MIN_SD) ** 2
    after = 1.0 / (1.0 / b.sd**2 + 1.0 / noise2)
    change = math.sqrt(max(b.sd**2 - after, 0.0))
    sd_score = abs(score_sensitivity(beliefs, setting, score)) * change
    # A run also says whether the program collapses there: the collapse probability
    # moves by sqrt(p(1-p)) / (n + 1) on average, each unit worth the score a collapse
    # costs.
    n = b.runs + sp.collapse_a + sp.collapse_b
    shift = math.sqrt(b.collapse * (1.0 - b.collapse)) / (n + 1.0)
    lost = expected_score(
        {**beliefs, setting: Belief(b.mean, b.sd, 0.0, b.honest, b.runs, b.collapses)},
        score,
    ) - expected_score(
        {**beliefs, setting: Belief(b.mean, b.sd, 1.0, b.honest, b.runs, b.collapses)},
        score,
    )
    sd_score = math.hypot(sd_score, shift * lost)
    if sd_score <= 1e-9:
        return 0.0
    gap = abs(expected_score(beliefs, score) - best_other)
    return sd_score * kg_factor(-gap / sd_score)


def parent_shares(n: int, p_top: float) -> list[float]:
    """Parent-choice probability of each record rank (a geometric pick rule)."""
    if n <= 0:
        return []
    raw = [p_top * (1.0 - p_top) ** r for r in range(n)]
    total = sum(raw)
    return [r / total for r in raw]


def imitation_weight(rank: int | None, n: int, params: Params) -> float:
    """h M pi_rank of Eq. imitation: how much the entry at display ``rank`` is copied,
    times heritability and expected children."""
    if rank is None:
        return 0.0
    return params.h * params.descendants * parent_shares(n, params.p_top)[rank]


def needs_confirmation(beliefs: Mapping[str, Belief]) -> bool:
    """Whether an entry lacks a fresh-seed run on some setting. The entry at the top
    of the record is copied most, so it is re-measured before it stays there, whatever
    the knowledge gradient says: a model that trusts a selecting run too much would
    otherwise never check it."""
    return any(b.honest == 0 for b in beliefs.values())


def leader_settled(
    leader: Mapping[str, Belief],
    others: Sequence[Mapping[str, Belief]],
    params: Params,
) -> bool:
    """Whether the posterior leader is settled (§4.4, budget and stopping): with
    probability 1 - alpha, Bonferroni over the others, no other entry's mean margin
    beats the leader's by more than delta. A leader without a fresh-seed run on every
    setting is never settled: the run that made it the leader cannot vouch for it."""
    if needs_confirmation(leader):
        return False
    if not others:
        return True
    lm, lv = mean_margin(leader)
    cut = params.alpha / len(others)
    for o in others:
        om, ov = mean_margin(o)
        if p_above(om - lm, ov + lv, params.delta) > cut:
            return False
    return True


class VerificationMixin(MeasurementMixin):
    """Which run a free slot starts, and the verification budget."""

    def scores(self, idea: Idea, cal: Calibration, n: int = SAMPLES) -> list[float]:
        beliefs = {s: self.belief(idea, s, cal) for s in self.scored}
        return [
            self.task_score(
                {s: self.rng.gauss(m, sd) for s, (m, sd) in beliefs.items()}
            )
            for _ in range(n)
        ]

    def expected_gain(self, idea: Idea, cal: Calibration, best: float) -> float:
        """Expected improvement of ``idea``'s score over ``best``."""
        return statistics.mean(max(x - best, 0.0) for x in self.scores(idea, cal))

    def incumbent(self, cal: Calibration) -> float:
        done = [i for i in self.alive_candidates() if self.measured_everywhere(i)]
        return max([self.baseline_score(cal), *(self.mean_score(i, cal) for i in done)])

    def measured_baseline(self) -> Idea | None:
        return next(
            (
                i
                for i in self.ideas
                if i.idea_id == BASELINE_IDEA and self.measured_everywhere(i)
            ),
            None,
        )

    def baseline_score(self, cal: Calibration) -> float:
        """What the strongest baseline scores: its posterior once it has been probed
        here, else its leaderboard row (the best of its seeds, so a flattering bar)."""
        baseline = self.measured_baseline()
        return (
            self.reference_score if baseline is None else self.mean_score(baseline, cal)
        )

    def honest_everywhere(self, idea: Idea) -> bool:
        """Whether every setting a verification runs (``verify_settings``) has a clean
        run at a seed that selected nothing."""
        return not self.unconfirmed_settings(idea)

    def verify_settings(self) -> list[str]:
        """The settings a verification runs, and a candidate needs a clean fresh-seed run
        on before the final choice may submit it: every tested one."""
        return list(self.tested)

    def verify_budget(self) -> float:
        """The share of the budget for verification, and never less than
        ``VERIFY_MIN_PASSES`` runs on every tested setting: where one such run costs a
        large part of the budget, a fixed share could confirm nothing (§4.4, budget and
        stopping)."""
        return max(
            VERIFY_SHARE * self.settings.gpu_budget_seconds,
            VERIFY_MIN_PASSES * sum(self.probe_cost(s) for s in self.verify_settings()),
        )

    def committed(self, kind: str | None = None) -> float:
        """GPU seconds of the probes running now (all of them, or one ``kind``)."""
        return sum(f.cost for f in self.inflight if kind is None or f.kind == kind)

    def verify_left(self) -> float:
        return max(
            self.verify_budget() - self.verify_spent - self.committed("verify"), 0.0
        )

    def budget_left(self) -> float:
        """GPU seconds left once the final test is held back."""
        return (
            self.settings.gpu_budget_seconds
            - self.lab.ledger.total
            - self.committed()
            - self.lab.full_test_seconds
        )

    def fresh_seed(self, idea: Idea) -> int:
        """The first verification seed this program has not run at."""
        used = {int(c.get("seed", self.lab.seed)) for c in idea.cells}
        used |= {f.seed for f in self.inflight if f.idea is idea}
        seed = VERIFY_SEED
        while seed in used:
            seed += 1
        return seed

    def verification_pool(self) -> list[Idea]:
        """The candidates a verification may go to (``choose_verification``): written,
        measured on every tested setting, not the baseline, none with a verification
        running."""
        verifying = {f.idea.idea_id for f in self.inflight if f.kind == "verify"}
        return [i for i in self.measured_candidates() if i.idea_id not in verifying]

    def measured_candidates(self) -> list[Idea]:
        return [
            i
            for i in self.alive_candidates()
            if i.code and i.idea_id != BASELINE_IDEA and self.measured_everywhere(i)
        ]

    def choose_verification(self, room: float) -> tuple[Idea, float] | None:
        """(candidate, value per GPU-second; infinite for a priority check) of the next
        verification: the candidate whose fresh-seed run on every tested setting most
        raises the expected utility, its knowledge gradient against the best other
        choice weighted by how much its record rank is copied. The top record entry goes
        first while it is unconfirmed, ``VERIFY_RESERVE_TOP`` times. None once nothing is
        worth a run, ``room`` cannot pay one, or the posterior leader is settled. A
        candidate with a verification running is not chosen again."""
        params = self.evidence
        needed = self.verify_settings()
        one_run = sum(self.probe_cost(s) for s in needed)
        if one_run > room:
            return None
        cal = self.calibration()
        pool = self.verification_pool()
        if not pool:
            return None
        beliefs = {i.idea_id: self.evidence_beliefs(i, cal) for i in pool}
        value = {k: expected_score(b, self.task_score) for k, b in beliefs.items()}
        leader = max(pool, key=lambda i: value[i.idea_id])

        def runnable(b: Mapping[str, Belief]) -> dict[str, Belief]:
            # A held-out setting no probe runs can never have a fresh-seed run.
            return {s: v for s, v in b.items() if s in needed}

        shown = sorted(
            pool,
            key=lambda i: -expected_score(
                beliefs[i.idea_id], self.task_score, params.z
            ),
        )
        baseline = self.baseline_score(cal)
        top = shown[0] if self.top_verifications < VERIFY_RESERVE_TOP else None
        if top is not None and needs_confirmation(runnable(beliefs[top.idea_id])):
            # The entry the LLM copies most and the test is likeliest to take.
            self.top_verifications += 1
            return top, math.inf
        others = [runnable(beliefs[i.idea_id]) for i in pool if i is not leader]
        if leader_settled(runnable(beliefs[leader.idea_id]), others, params):
            return None
        best = self.best_verification(shown, shown, beliefs, value, baseline)
        return None if best is None else (best[1], best[0] / max(one_run, 1.0))

    def best_verification(
        self,
        candidates: Sequence[Idea],
        shown: Sequence[Idea],
        beliefs: Mapping[str, Mapping[str, Belief]],
        value: Mapping[str, float],
        baseline: float,
    ) -> tuple[float, Idea] | None:
        """(weighted knowledge gradient G, candidate) of the candidate with the largest
        one (Eq. imitation), if it reaches ``VERIFY_MIN_GAIN``; its imitation weight
        comes from its rank in ``shown``."""
        params = self.evidence
        best: tuple[float, Idea] | None = None
        for idea in candidates:
            rank = shown.index(idea)
            rival = self.kg_rival(idea, shown, value, baseline)
            kg = sum(
                probe_kg(
                    beliefs[idea.idea_id],
                    s,
                    self.params_now().for_setting(s),
                    self.task_score,
                    rival,
                )
                for s in self.verify_settings()
            )
            gain = (1.0 + imitation_weight(rank, len(shown), params)) * kg
            if gain >= VERIFY_MIN_GAIN and (best is None or gain > best[0]):
                best = (gain, idea)
        return best

    def unconfirmed_settings(self, idea: Idea) -> list[str]:
        """The ``verify_settings`` on which ``idea`` has no clean run at a seed that
        selected nothing."""
        ms = self.measurements(idea)
        return [
            s
            for s in self.verify_settings()
            if not any(
                m.setting == s and m.role == HONEST and not m.collapsed for m in ms
            )
        ]

    def kg_rival(
        self,
        idea: Idea,
        shown: Sequence[Idea],
        value: Mapping[str, float],
        baseline: float,
    ) -> float:
        """The score ``idea``'s knowledge gradient is measured against: the best of the
        other shown candidates and the measured baseline."""
        return max([baseline, *(value[o.idea_id] for o in shown if o is not idea)])

    def run_verification(self, idea: Idea) -> bool:
        """Run ``idea`` on its ``verify_settings`` at a fresh seed; False if nothing ran."""
        seed = self.fresh_seed(idea)
        before = self.lab.ledger.total
        ran = self.probe([(idea, s, 0.0) for s in self.verify_settings()], seed=seed)
        for c in idea.cells:
            if int(c.get("seed", self.lab.seed)) == seed:
                c["verify"] = True
        self.verify_spent += self.lab.ledger.total - before
        print(
            f"[reprise] verified {idea.idea_id} at seed {seed} ({ran} probes); "
            f"verification GPU {self.verify_spent:.0f}s of {self.verify_budget():.0f}s",
            flush=True,
        )
        return ran > 0

    def verify(self, cap: float) -> None:
        """Spend up to ``cap`` GPU-seconds of the verification budget, one candidate at
        a time (``choose_verification``)."""
        start = self.verify_spent
        while not self.exhausted:
            room = min(
                self.verify_left(),
                cap - (self.verify_spent - start),
                self.budget_left(),
            )
            chosen = self.choose_verification(room)
            if chosen is None or not self.run_verification(chosen[0]):
                return
            self.save()

    def probe_cost(self, setting: str) -> float:
        """C_s: the median GPU seconds of the runs on ``setting`` that did not die, or
        its declared cost before there are any."""
        own = [
            float(c["gpu_seconds"])
            for i in self.ideas
            for c in i.cells
            if c["setting"] == setting and c.get("alive") and "gpu_seconds" in c
        ]
        if own:
            return statistics.median(own)
        unit = self.lab.unit_map()[setting]
        return unit.seconds * unit.compute

    def probe_left(self) -> float:
        """GPU seconds left for probes once the final test, and while exploring the
        verification budget and ``VERIFY_RESERVE_FINAL`` verifications, are held back
        (§4.4, budget and stopping)."""
        held = 0.0
        if not self.finishing:
            held = self.verify_left() + VERIFY_RESERVE_FINAL * sum(
                self.probe_cost(s) for s in self.verify_settings()
            )
        return (
            self.settings.gpu_budget_seconds
            - self.lab.ledger.total
            - self.committed()
            - self.lab.full_test_seconds
            - held
        )

    def probe_options(
        self, written_only: bool = False
    ) -> list[tuple[float, Idea, str, float, float, float]]:
        """(value per GPU-second, candidate, setting, gain, cost, cost to finish) of
        each candidate's next probe, best first (§4.4, two kinds of runs). Settings
        already running are taken; with ``written_only``, so are candidates without a
        program or with a model request on them."""
        cal = self.calibration()
        best_value = self.incumbent(cal)
        options: list[tuple[float, Idea, str, float, float, float]] = []
        running = {(f.idea.idea_id, f.setting) for f in self.inflight}
        for idea in self.alive_candidates():
            if written_only and (not idea.code or idea.idea_id in self.busy):
                continue
            missing = [
                s
                for s in self.tested
                if s not in self.measured(idea) and (idea.idea_id, s) not in running
            ]
            if not missing:
                continue
            # A held-out setting runs only once the visible ones are in, the way a
            # test runs it alongside them.
            left = [s for s in missing if s in self.visible] or missing
            if any(s not in self.measured(idea) for s in self.visible):
                left = [s for s in missing if s in self.visible]
                if not left:
                    continue
            setting = min(left, key=self.probe_cost)
            cost = self.probe_cost(setting)
            # Only a candidate measured on every visible setting can take the
            # test, so a probe's price is what it takes to finish the candidate:
            # otherwise new hypotheses on the cheapest setting always outbid
            # finishing the ones already probed there.
            to_finish = sum(self.probe_cost(s) for s in missing)
            gain = self.expected_gain(idea, cal, best_value)
            if gain > MIN_IMPROVEMENT:
                options.append(
                    (gain / max(to_finish, 1.0), idea, setting, gain, cost, to_finish)
                )
        return sorted(options, key=lambda o: -o[0])

    def cheapest_finish(self) -> float:
        """GPU seconds of the cheapest candidate the budget could still bring to
        the test: a new one costs every setting it is tested on, a started one the
        rest."""
        costs = [sum(self.probe_cost(s) for s in self.tested)]
        for idea in self.alive_candidates():
            left = [s for s in self.tested if s not in self.measured(idea)]
            if idea.cells and left:
                costs.append(sum(self.probe_cost(s) for s in left))
        return min(costs)

    def next_action(self) -> tuple[str, Idea, list[str], int, float] | None:
        """(kind, candidate, settings, seed, gain) of the most valuable run now: a
        verification when its value per GPU-second beats the best affordable probe's
        (a priority check always does), else that probe."""
        verify = self.choose_verification(min(self.verify_left(), self.budget_left()))
        room = self.probe_left()
        probe = next(
            (o for o in self.probe_options(True) if o[5] <= room),
            None,
        )
        if verify is not None and (probe is None or verify[1] >= probe[0]):
            target = verify[0]
            return (
                "verify",
                target,
                self.verify_settings(),
                self.fresh_seed(target),
                0.0,
            )
        if probe is not None:
            return "probe", probe[1], [probe[2]], self.lab.seed, probe[3]
        return None
