# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The reliability-learned measurement model (§4.3).

A clean run measures a program's margin over the best baseline plus a seed effect and
run noise; runs at the search seed carry an offset common to all programs, removed
before they enter the likelihood; a run collapses with a per-program rate under a beta
prior. The prior of a hypothesis is the LLM's predicted margin, calibrated online and
pooled with the runs of its constant variants. Per-setting reliability parameters are
fitted offline or set by hand, and refreshed from the run's own measurements.
``expected_score`` turns per-setting beliefs into J, the expected task score.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, cast

from .mlsbench_seam import ScoreSpecBundle
from .novelty import tokens as novelty_tokens
from .state import BASELINE_IDEA, Idea, SearchState

logger: logging.Logger = logging.getLogger(__name__)

COLLAPSED_ACC = 10.0
"""A run at or below this accuracy collapsed."""
AGENT_SEED = 42
SEED42 = "seed42"
"""A run at the search seed, where every selection is made."""
HONEST = "honest"
"""A run at a fresh seed, which selected nothing."""
ROLES = (SEED42, HONEST)
DEAD_EFFECT = -20.0
"""The margin a collapsed setting is scored at (x-dagger of Eq. J), and the effect
recorded for a run that died."""
MIN_SD = 0.05
FLAT_SD = 1e3
"""A prior SD that leaves a belief to its measurements."""
Score = Callable[[Mapping[str, float]], float]

PRIOR_BIAS = 0.0

PRIOR_SLOPE = 0.5
"""Models under-predict nothing so much as their own optimism: Bansal et al. 2026,
*Can LLMs predict the outcomes of machine learning experiments?* (arXiv 2610.22599),
fit slopes of 0.2-0.6 for measured on predicted gains."""

PRIOR_POINTS = 3.0
"""Pseudo-observations holding the calibration at the prior until probes outweigh it."""

PRIOR_SPREAD = 1.0

MIN_SPREAD = 0.3

COLLAPSE_EFFECT = -10.0
"""A probe this far below the best baseline failed to train (a model can collapse to
chance on some programs and seeds); it counts against its idea but, like a dead run,
says nothing about how predictions map to outcomes, so calibration leaves it out."""

VARIANT_SD_SHARE = 0.5
"""A change of constants moves a program's true margin by this share of a run's seed
noise, as an SD (§4.3, runs of variants)."""


@dataclass(frozen=True)
class SettingParams:
    """Reliability of one setting's runs, in accuracy points against its anchor (the
    best baseline in the leaderboard the agent reads)."""

    sigma_same: float
    """SD of a same-seed rerun."""
    sigma_new: float
    """SD of a run at a new seed around the program's mean (shared seed effect included)."""
    mu: float
    """Population mean margin of programs that trained."""
    tau: float
    """True spread between programs."""
    admission_bias: float = 0.0
    """Fitted with the others and kept in the parameter files; no run of the agent is
    an admitting one, so it is never applied."""
    seed42_bias: float = 0.0
    """Mean of another agent-seed measurement minus the program's honest mean."""
    collapse_a: float = 0.2
    collapse_b: float = 9.8
    """Beta prior on a program's total-collapse rate on this setting."""

    @property
    def collapse_rate(self) -> float:
        return self.collapse_a / (self.collapse_a + self.collapse_b)


@dataclass(frozen=True)
class Params:
    """Reliability parameters of one task (Phi), and the harness's decision constants."""

    settings: Mapping[str, SettingParams]
    delta: float = 0.1
    """Indifference band on the mean margin, in points."""
    h: float = 0.5
    """Heritability of a parent's true margin in its children."""
    p_top: float = 0.55
    """Share of parent picks the first displayed entry gets; each next entry gets that
    share of what is left."""
    z: float = 2.0
    """Posterior SDs added in the optimistic index."""
    descendants: float = 2.0
    """Expected children of an entry picked as parent (M in Eq. imitation)."""
    alpha: float = 0.1
    """Sequential stop: error rate of 'no entry beats the leader by delta'."""
    source: str = "hand"
    fallback: SettingParams = field(
        default_factory=lambda: SettingParams(
            sigma_same=0.3, sigma_new=0.5, mu=0.0, tau=1.0
        )
    )

    def for_setting(self, setting: str) -> SettingParams:
        return self.settings.get(setting, self.fallback)


def params_to_json(params: Params) -> dict[str, Any]:
    out = asdict(params)
    out["settings"] = {s: asdict(p) for s, p in params.settings.items()}
    return out


def params_from_json(data: Mapping[str, Any]) -> Params:
    known = {
        f for f in Params.__dataclass_fields__ if f not in ("settings", "fallback")
    }
    settings = {
        str(s): SettingParams(**{k: float(v) for k, v in p.items()})
        for s, p in dict(data.get("settings") or {}).items()
    }
    rest = {k: data[k] for k in known if k in data}
    if "fallback" in data:
        rest["fallback"] = SettingParams(
            **{k: float(v) for k, v in data["fallback"].items()}
        )
    return Params(settings=settings, **rest)


def hand_params(
    noise: Mapping[str, float],
    prior: Mapping[str, tuple[float, float]],
    **constants: Any,
) -> Params:
    """Hand-set reliability (§4.3): the configured seed noise for every seed,
    ``prior`` as the population prior, no offsets, and a Beta(0.2, 9.8) collapse
    prior (a 2% rate)."""
    settings = {
        s: SettingParams(
            sigma_same=sd,
            sigma_new=sd,
            mu=prior.get(s, (0.0, 1.0))[0],
            tau=prior.get(s, (0.0, 1.0))[1],
        )
        for s, sd in noise.items()
    }
    return Params(settings=settings, source="hand", **constants)


def load_evidence(path: str, task: str) -> Params | str:
    """``--evidence``: "hand", or a JSON of fitted parameters keyed by task (or one
    task's parameters alone)."""
    if path == "hand":
        return path
    data = json.loads(Path(path).read_text())
    found = data[task] if task in data else data
    if found == "hand":
        return "hand"
    params = params_from_json(found)
    if not params.settings:
        raise ValueError(f"--evidence {path} has no parameters for {task}")
    return params


@dataclass(frozen=True)
class Measurement:
    setting: str
    seed: int
    accuracy: float | None
    """None: the run produced no accuracy (crash, timeout), counted as collapsed."""
    role: str = HONEST
    runs: int = 1
    """Same-seed runs this accuracy averages."""

    @property
    def collapsed(self) -> bool:
        return self.accuracy is None or self.accuracy <= COLLAPSED_ACC


def role_of(seed: int, agent_seed: int = AGENT_SEED) -> str:
    return SEED42 if seed == agent_seed else HONEST


def bias_of(role: str, sp: SettingParams) -> float:
    return sp.seed42_bias if role == SEED42 else 0.0


@dataclass(frozen=True)
class Belief:
    """What the evidence says about a program on one setting."""

    mean: float
    """Posterior mean margin of a run that trains, against the anchor."""
    sd: float
    collapse: float
    """Posterior probability that the next run collapses."""
    honest: int
    """Distinct seeds that selected nothing with a clean run."""
    runs: int
    collapses: int
    seeds: int = 0
    """Distinct seeds with a clean run."""


def setting_belief(
    ms: Sequence[Measurement],
    anchor: float,
    sp: SettingParams,
    prior: tuple[float, float] | None = None,
) -> Belief:
    """Normal-normal posterior of the clean-run margin from ``prior`` (mean, SD), by
    default the population N(mu, tau^2): measurements at one seed share that seed's
    draw (variance sigma_int^2 plus sigma_same^2 over their runs); offsets by role are
    removed first (Eq. likelihood). The collapse probability is the beta-binomial
    posterior mean of the program's rate, every collapse charged to the program."""
    mean0, sd0 = prior if prior is not None else (sp.mu, sp.tau)
    prec = 1.0 / max(sd0, MIN_SD) ** 2
    num = mean0 * prec
    s_int2 = max(sp.sigma_new**2 - sp.sigma_same**2, 0.0)
    by_seed: dict[int, list[Measurement]] = {}
    collapses = runs = honest = 0
    owned = counted = 0.0
    for m in ms:
        runs += m.runs
        if m.collapsed:
            collapses += m.runs
            owned += m.runs
            counted += m.runs
            continue
        counted += m.runs
        by_seed.setdefault(m.seed, []).append(m)
    for group in by_seed.values():
        n = sum(m.runs for m in group)
        # The seed's least honest run decides its role.
        role = min((m.role for m in group), key=ROLES.index)
        honest += role == HONEST
        value = (
            sum(float(m.accuracy) * m.runs for m in group if m.accuracy is not None) / n
            - anchor
            - bias_of(role, sp)
        )
        var = s_int2 + max(sp.sigma_same, MIN_SD) ** 2 / n
        prec += 1.0 / var
        num += value / var
    collapse = (owned + sp.collapse_a) / (counted + sp.collapse_a + sp.collapse_b)
    return Belief(
        mean=num / prec,
        sd=math.sqrt(1.0 / prec),
        collapse=collapse,
        honest=honest,
        runs=runs,
        collapses=collapses,
        seeds=len(by_seed),
    )


def combine(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    """(mean, SD) of the product of two independent normal beliefs."""
    pa, pb = 1.0 / max(a[1], MIN_SD) ** 2, 1.0 / max(b[1], MIN_SD) ** 2
    return (a[0] * pa + b[0] * pb) / (pa + pb), math.sqrt(1.0 / (pa + pb))


def family_prior(
    siblings: Sequence[tuple[float, float]], variant_sd: float
) -> tuple[float, float] | None:
    """The prior on a program from its constant variants' own estimates, (mean, SD)
    from their clean runs alone: their precision-weighted mean, widened by how much a
    change of constants moves the true margin (``variant_sd``). None without siblings.

    Programs that differ only in constants measure alike, and pooling a program's first
    probe with its siblings' predicts its fresh-seed runs 3-22% better than the probe
    alone (§4.3, runs of variants)."""
    if not siblings:
        return None
    mean, sd = siblings[0]
    for other in siblings[1:]:
        mean, sd = combine((mean, sd), other)
    return mean, math.hypot(sd, variant_sd)


def data_only(ms: Sequence[Measurement], anchor: float, sp: SettingParams) -> Belief:
    """A setting's belief from its clean runs alone (a flat prior)."""
    return setting_belief(ms, anchor, sp, (0.0, FLAT_SD))


ONLINE_NOISE_DF = 10.0
"""Degrees of freedom the fitted sigma_new counts for against a run's own spread."""
ONLINE_RATE_RUNS = 20.0
"""Runs the fitted collapse rate counts for against a run's own runs."""


def online_setting(
    sp: SettingParams, programs: Sequence[Sequence[Measurement]]
) -> SettingParams:
    """One setting's parameters refreshed by a run's own measurements of it (§4.3,
    learning the reliability parameters): sigma_new by the conjugate update of each
    program's spread across seeds (role offsets removed first), and the population
    collapse rate by its beta update, the prior's weight a + b kept. The population
    mean, spread and offsets stay as loaded. The refreshed sigma_new is floored at the
    loaded sigma_same, which hand-set parameters (and many fits) make equal to
    sigma_new, so it can only rise."""
    ss, df, collapses, runs = 0.0, 0.0, 0.0, 0.0
    for ms in programs:
        by_seed: dict[int, list[float]] = {}
        for m in ms:
            if m.collapsed:
                collapses += m.runs
                runs += m.runs
                continue
            runs += m.runs
            by_seed.setdefault(m.seed, []).append(
                float(cast(float, m.accuracy)) - bias_of(m.role, sp)
            )
        values = [sum(v) / len(v) for v in by_seed.values()]
        if len(values) >= 2:
            mean = sum(values) / len(values)
            ss += sum((v - mean) ** 2 for v in values)
            df += len(values) - 1
    sigma2 = (ONLINE_NOISE_DF * sp.sigma_new**2 + ss) / (ONLINE_NOISE_DF + df)
    weight = sp.collapse_a + sp.collapse_b
    rate0 = sp.collapse_a / weight if weight > 0 else 0.0
    rate = (ONLINE_RATE_RUNS * rate0 + collapses) / (ONLINE_RATE_RUNS + runs)
    sigma_new, sigma_same = max(math.sqrt(sigma2), sp.sigma_same), sp.sigma_same
    return replace(
        sp,
        sigma_same=sigma_same,
        sigma_new=sigma_new,
        collapse_a=rate * weight,
        collapse_b=(1.0 - rate) * weight,
    )


def online_params(params: Params, programs: Sequence[Sequence[Measurement]]) -> Params:
    """``params`` with every setting refreshed by ``online_setting``."""
    settings = {
        s: online_setting(
            params.for_setting(s),
            [[m for m in ms if m.setting == s] for ms in programs],
        )
        for s in {m.setting for ms in programs for m in ms} | set(params.settings)
    }
    return replace(params, settings=settings)


def expected_score(
    beliefs: Mapping[str, Belief], score: Score, z: float = 0.0
) -> float:
    """Expected task score of the next full test (Eq. J): each setting at its
    posterior mean plus ``z`` SDs if it trains, at DEAD_EFFECT if it collapses.
    Patterns with two or more collapses are scored with every setting collapsed."""
    ok = {s: b.mean + z * b.sd for s, b in beliefs.items()}
    p_none = math.prod(1.0 - b.collapse for b in beliefs.values())
    total = p_none * score(ok)
    single = 0.0
    for s, b in beliefs.items():
        others = math.prod(1.0 - c.collapse for t, c in beliefs.items() if t != s)
        mass = b.collapse * others
        single += mass
        total += mass * score({**ok, s: DEAD_EFFECT})
    rest = max(1.0 - p_none - single, 0.0)
    if rest > 0:
        total += rest * score(dict.fromkeys(beliefs, DEAD_EFFECT))
    return total


def setting_scores(
    scoring: ScoreSpecBundle, metrics: Mapping[str, float]
) -> dict[str, float]:
    """Each visible setting's own score, from the spec reduced to that setting."""
    settings = getattr(scoring.spec, "settings", None)
    if not isinstance(settings, Mapping):
        return {}
    record = {"seed": "mean", **metrics}
    scores: dict[str, float] = {}
    for name, setting in settings.items():
        try:
            single = copy.copy(scoring.spec)
            single.settings = {name: setting}
            value = float(scoring.score_record(single, record, scoring.anchors))
        except Exception as exc:  # noqa: BLE001 - a setting its metrics cannot score has no effect
            logger.info("setting %s is not scorable from this test: %s", name, exc)
            continue
        if math.isfinite(value):
            scores[str(name)] = value
    return scores


def mean_margin(beliefs: Mapping[str, Belief]) -> tuple[float, float]:
    """(mean, variance) of the margin averaged over settings, clean runs."""
    n = max(len(beliefs), 1)
    return (
        sum(b.mean for b in beliefs.values()) / n,
        sum(b.sd**2 for b in beliefs.values()) / n**2,
    )


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def normal_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def p_above(mean: float, var: float, threshold: float) -> float:
    return 1.0 - normal_cdf((threshold - mean) / math.sqrt(max(var, 1e-12)))


@dataclass
class Calibration:
    """Measured effect ~ bias + slope * predicted, residual SD ``spread``."""

    bias: float = PRIOR_BIAS
    slope: float = PRIOR_SLOPE
    spread: float = PRIOR_SPREAD
    pairs: int = 0


def calibrate(pairs: Sequence[tuple[float, float]], noise: float) -> Calibration:
    """Least squares of measured on predicted, held toward the prior line
    (``PRIOR_BIAS``, ``PRIOR_SLOPE``) by ``PRIOR_POINTS`` pseudo-pairs at predictions
    of -1 and +1 (§4.3, calibrated priors)."""
    bias0, slope0, spread0 = PRIOR_BIAS, PRIOR_SLOPE, PRIOR_SPREAD
    points = PRIOR_POINTS
    k = points / 2
    anchors = [(-1.0, bias0 - slope0), (1.0, bias0 + slope0)]
    weighted = [(p, o, 1.0) for p, o in pairs] + [(p, o, k) for p, o in anchors]
    w = sum(c for _, _, c in weighted)
    mp = sum(p * c for p, _, c in weighted) / w
    mo = sum(o * c for _, o, c in weighted) / w
    sxx = sum(c * (p - mp) ** 2 for p, _, c in weighted)
    sxy = sum(c * (p - mp) * (o - mo) for p, o, c in weighted)
    slope = sxy / sxx if sxx else slope0
    bias = mo - slope * mp
    if not pairs:
        return Calibration()
    residual = statistics.mean((o - bias - slope * p) ** 2 for p, o in pairs)
    excess = max(residual - noise * noise, MIN_SPREAD**2)
    n = len(pairs)
    spread = math.sqrt((n * excess + points * spread0**2) / (n + points))
    return Calibration(bias=bias, slope=slope, spread=max(spread, MIN_SPREAD), pairs=n)


def calibration_pairs(
    cells: Iterable[Mapping[str, Any]], collapse: float = COLLAPSE_EFFECT
) -> list[tuple[float, float]]:
    """(predicted, measured) of the probes that trained."""
    return [
        (float(c["predicted"]), float(c["effect"]))
        for c in cells
        if c.get("predicted") is not None
        and c.get("alive")
        and float(c["effect"]) > collapse
    ]


def held_out_prior(cal: Calibration, predicted: float) -> tuple[float, float]:
    """Prior mean and SD of an effect on a setting no probe can run.

    The bias fitted on the visible settings is mostly each one's own gap to its best
    baseline, which does not carry over: the same programs can average below the best
    baseline on every visible setting and above it on the held-out one. Only the slope
    transfers; the unknown offset widens the spread instead.
    """
    return cal.slope * predicted, math.hypot(cal.spread, cal.bias)


class MeasurementMixin(SearchState):
    """The search's side of the measurement model: the task score of per-setting
    margins, calibrated priors, posteriors and J for each candidate."""

    def task_score(self, effects: Mapping[str, float]) -> float:
        """The task's score over the settings in ``effects``, accuracies being the
        best baseline's plus ``effects`` (§4.3, from beliefs to a score)."""
        metrics: dict[str, float] = {}
        for s, e in effects.items():
            metrics[self.metric[s]] = self.best[s] + e
        per = setting_scores(self.full_scoring, metrics)
        values = [max(per.get(s, 0.0), 0.01) for s in effects]
        return (
            math.exp(sum(math.log(v) for v in values) / len(values)) if values else 0.0
        )

    def noise_for(self, setting: str) -> float:
        return self.noise_by_setting.get(setting, self.noise)

    def pooled_noise(self) -> float:
        """The seed noise of a probe on a visible setting taken at random, for what
        pools probes across settings."""
        if not self.visible:
            return self.noise
        return math.sqrt(statistics.mean(self.noise_for(s) ** 2 for s in self.visible))

    def calibration_pairs(self) -> list[tuple[float, float]]:
        """(predicted, measured) of the trained probes."""
        # Held-out settings sit at their own offset from the best baseline
        # (held_out_prior), so their probes stay out of the visible calibration.
        cells: Iterable[Mapping[str, Any]] = (
            c for i in self.ideas for c in i.cells if c["setting"] not in self.held_out
        )
        return calibration_pairs(cells, self.collapse_effect)

    def calibration(self) -> Calibration:
        return calibrate(self.calibration_pairs(), self.pooled_noise())

    def pool_prior(self) -> tuple[float, float]:
        """A setting without a prediction: the spread of what probes have measured so
        far."""
        effects = [
            float(c["effect"]) for i in self.ideas for c in i.cells if c.get("alive")
        ]
        if len(effects) < 2:
            return 0.0, PRIOR_SPREAD
        spread = math.sqrt(
            max(statistics.variance(effects) - self.pooled_noise() ** 2, MIN_SPREAD**2)
        )
        return statistics.mean(effects), spread

    def prior(self, idea: Idea, setting: str, cal: Calibration) -> tuple[float, float]:
        if idea.idea_id == BASELINE_IDEA:
            row = self.table.get(
                self.lab.reference_source.removeprefix("baseline "), {}
            )
            return row.get(setting, self.best[setting]) - self.best[setting], cal.spread
        predicted = idea.predicted.get(setting) if idea.predicted else None
        if predicted is None:
            return self.pool_prior()
        if setting in self.held_out:
            return held_out_prior(cal, float(predicted))
        return cal.bias + cal.slope * float(predicted), cal.spread

    def belief(self, idea: Idea, setting: str, cal: Calibration) -> tuple[float, float]:
        """Posterior mean and SD of ``idea``'s effect on ``setting``."""
        probes = [c for c in idea.cells if c["setting"] == setting]
        if any(not c.get("alive") for c in probes):
            return DEAD_EFFECT, 0.01
        b = self.evidence_belief(idea, setting, cal)
        return b.mean, b.sd

    def mean_score(self, idea: Idea, cal: Calibration) -> float:
        return self.task_score({s: self.belief(idea, s, cal)[0] for s in self.scored})

    def choice_score(self, idea: Idea, cal: Calibration) -> float:
        """J: the expected task score with each setting's collapse risk priced in
        (§4.3)."""
        return expected_score(self.evidence_beliefs(idea, cal), self.task_score)

    def measurements(self, idea: Idea) -> list[Measurement]:
        """The idea's runs as the measurement model reads them: a run at the task's
        seed carries that seed's offset, a run at any other seed is honest."""
        out = []
        for c in idea.cells:
            seed = int(c.get("seed", self.lab.seed))
            accuracy = c.get("accuracy") if c.get("alive") else None
            out.append(
                Measurement(
                    setting=c["setting"],
                    seed=seed,
                    accuracy=None if accuracy is None else float(accuracy),
                    role=str(c.get("role") or role_of(seed, self.lab.seed)),
                    runs=max(1, int(c.get("seeds") or 1)),
                )
            )
        return out

    def evidence_belief(self, idea: Idea, setting: str, cal: Calibration) -> Belief:
        """A hypothesis starts from its calibrated prediction and the baseline from its
        table row (``prior``), combined with what its constant variants' own runs say
        (``family_prior``)."""
        sp = self.params_now().for_setting(setting)
        prior = self.prior(idea, setting, cal)
        estimates = []
        for sib in self.variant_siblings(idea):
            ms = [m for m in self.measurements(sib) if m.setting == setting]
            if any(not m.collapsed for m in ms):
                b = data_only(ms, self.best[setting], sp)
                estimates.append((b.mean, b.sd))
        family = family_prior(estimates, VARIANT_SD_SHARE * sp.sigma_new)
        if family is not None:
            prior = combine(prior, family)
        return setting_belief(
            [m for m in self.measurements(idea) if m.setting == setting],
            self.best[setting],
            sp,
            prior,
        )

    def evidence_beliefs(self, idea: Idea, cal: Calibration) -> dict[str, Belief]:
        return {s: self.evidence_belief(idea, s, cal) for s in self.scored}

    def variant_siblings(self, idea: Idea) -> list[Idea]:
        """The other written candidates of this run (the measured baseline among them)
        whose tokens, with numbers and strings masked (``novelty.tokens``), are those of
        ``idea``: they differ from it only in constants. A layout twin, whose runs
        ``idea`` copies (``twin_probe``), is not also a variant."""
        if not idea.code or idea.idea_id == BASELINE_IDEA:
            return []
        written = [
            i for i in self.ideas if i.code and i is not idea and i.code != idea.code
        ]
        layout = " ".join(idea.code.split())
        written = [i for i in written if " ".join(i.code.split()) != layout]
        key = (idea.idea_id, hash(idea.code), len(written))
        if key not in self._siblings:
            mine_tokens = novelty_tokens(idea.code)
            same = [i for i in written if novelty_tokens(i.code) == mine_tokens]
            self._siblings[key] = [i.idea_id for i in same]
        by_id = {i.idea_id: i for i in self.ideas}
        return [by_id[i] for i in self._siblings[key] if i in by_id]

    def params_now(self) -> Params:
        """The reliability parameters in force: refreshed online, or as loaded."""
        return self.live or self.evidence

    def refresh_online(self) -> None:
        """Refit each setting's seed noise and collapse rate from this run's own runs
        (§4.3, learning the reliability parameters)."""
        params = self.evidence
        own = [
            [
                m
                for m, c in zip(self.measurements(i), i.cells)
                if not c.get("record") and not c.get("copied")
            ]
            for i in self.ideas
            if i.cells
        ]
        self.live = online_params(params, own)
