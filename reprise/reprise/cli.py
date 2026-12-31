# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Reprise in the agent's seat of an MLS-Bench task, from the command line.

    python -m reprise.cli TASK --model PROVIDER/MODEL --config RUNTIME.yaml
        --gpu-budget-seconds B [--unit-seconds LABEL=S ...] [--evidence PARAMS.json]

MLS-Bench owns the workspace, the eval (``tools.test``), the leaderboard and the run
log; ``mlsbench_seam`` writes a candidate into the task's editable region(s) and
spends the test on it, and ``lab`` runs whole settings on MLS-Bench's local GPU
scheduler. ``run_agent`` sets the run up and hands it to ``search.ProbeSearch``.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import logging
import math
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .endpoint import apply_request_options, request_options
from .lab import CellLab, SchedulerBackend
from .measurement import load_evidence, setting_scores
from .mlsbench_seam import (
    assemble_program,
    BASELINE_FALLBACK_ID,
    baseline_rows,
    DEFAULT_TEST_TIME,
    EditPlan,
    finalize_submission,
    install_stop_signal,
    LabelLookupBoard,
    load_global_config,
    load_visible_score_spec,
    numeric_columns,
    parse_test_time,
    plan_context,
    problem_description,
    resolve_edit_plan,
    resolve_root_score,
    ScoreSpecBundle,
    SlotEvaluator,
)
from .novelty import novelty_rules
from .search import format_score, ProbeSearch, ToolCaller
from .state import Reference, RepriseSettings, TaskContext

logger: logging.Logger = logging.getLogger(__name__)

AGENT_LABEL = "reprise"
"""The run directory and the summary key of this agent's runs, and the prefix of its
leaderboard rows."""


def strongest_baseline(scoring: ScoreSpecBundle, rows: Mapping[str, dict]) -> Reference:
    """The leaderboard baseline with the highest visible score.

    The scorer anchors its scale on the task's baselines, so beating the
    strongest one on a setting is what an improvement there means; the starting
    code, which the leaderboard cannot score on most tasks, is not the bar.
    """
    best = Reference(source="none")
    for name, row in rows.items():
        metrics = numeric_columns(row)
        record = {"seed": "mean", **metrics}
        try:
            total = float(scoring.score_record(scoring.spec, record, scoring.anchors))
        except Exception as exc:  # noqa: BLE001 - an unscorable row is no reference
            logger.warning("score_spec rejected baseline %s: %s", name, exc)
            continue
        if math.isfinite(total) and (best.total is None or total > best.total):
            best = Reference(
                source=f"leaderboard:{name}",
                total=total,
                settings=setting_scores(scoring, metrics),
            )
    return best


def reference_program(
    agent: Any,
    texts: Mapping[str, str],
    reference: Reference,
    declared: Mapping[str, Any],
) -> tuple[dict[str, str], str]:
    """The editable files as the measured baseline runs them: the strongest
    baseline's edit ops applied, or the starting code when it has none."""
    if not reference.source.startswith("leaderboard:"):
        return dict(texts), "the starting code"
    return baseline_program(
        agent, texts, reference.source.removeprefix("leaderboard:"), declared
    )


def baseline_program(
    agent: Any, texts: Mapping[str, str], name: str, declared: Mapping[str, Any]
) -> tuple[dict[str, str], str]:
    """The editable files with baseline ``name``'s edit ops applied, or the
    starting code when it has none."""
    config = declared.get(name)
    ops = (config or {}).get("edit_ops")
    apply = getattr(agent, "_apply_edit_ops", None)
    if not ops or apply is None:
        return dict(texts), "the starting code"
    edit_file = Path(agent.project_root) / "tasks" / agent.task_name / str(ops)
    try:
        return {f: apply(t, edit_file, f) for f, t in texts.items()}, f"baseline {name}"
    except Exception as exc:  # noqa: BLE001 - a broken edit file leaves the starting code
        logger.warning(
            "could not apply %s: %s; cells compare to the starting code", edit_file, exc
        )
        return dict(texts), "the starting code"


def build_lab(
    agent: Any,
    plan: EditPlan,
    texts: Mapping[str, str],
    reference: Reference,
    declared: Mapping[str, Any],
    run_dir: Path,
) -> CellLab:
    """The runs' lab: the slots frozen as the workspace stands now (the final test
    moves them), the reference's files, and MLS-Bench's scheduler."""
    settings: RepriseSettings = agent.settings
    tools = agent.tools
    frozen = copy.deepcopy(plan)
    reference_texts, source = reference_program(agent, texts, reference, declared)
    seeds = list(
        getattr(tools, "seeds", None) or agent.config_task.get("seeds") or [42]
    )
    entries = [
        e for e in getattr(tools, "test_cmd_entries", None) or [] if isinstance(e, dict)
    ]
    full_test = len(seeds) * sum(
        float(
            settings.unit_seconds.get(str(e.get("label")))
            or parse_test_time(e.get("time", DEFAULT_TEST_TIME))
        )
        * float(e.get("compute", 1.0) or 1.0)
        for e in entries
    )
    root = run_dir / "lab"
    hide_hidden = bool(getattr(agent, "global_config", {}).get("hide_hidden"))
    backend = SchedulerBackend(
        tools=tools,
        plan=frozen,
        root_dir=root,
        seed=int(seeds[0]),
        unit_seconds=settings.unit_seconds,
        held_out=settings.probe_held_out_runs and not hide_hidden,
    )
    return CellLab(
        backend,
        plan=frozen,
        base_texts=texts,
        reference_texts=reference_texts,
        reference_source=source,
        seed=int(seeds[0]),
        full_test_seconds=full_test,
    )


def run_agent(agent: Any) -> dict[str, Any]:
    """The agent's whole run: MLS-Bench setup, the search, final submission.

    A module function so it can run against stand-ins for what ``BaseAgent``
    builds (``tools``, ``logger``, ``project_root``, ...) with no MLS-Bench tree.
    """
    settings: RepriseSettings = agent.settings
    tools, run_logger, plan = agent.tools, agent.logger, agent.plan
    run_dir = Path(run_logger.log_dir) / AGENT_LABEL
    state_path = run_dir / "state.json"
    agent.setup_workspace()
    task_prompt = agent.build_initial_prompt()
    run_logger.reset()
    run_logger.log_initial_prompt(task_prompt)
    run_logger._append({"role": "_meta", "exp_name": tools.exp_name})
    run_dir.mkdir(parents=True, exist_ok=True)

    scoring = load_visible_score_spec(
        agent.project_root, agent.task_name, agent.config_task
    )
    probe = SlotEvaluator(
        tools=tools, plan=plan, scoring=scoring, run_logger=run_logger
    )
    probe.sync_plan()
    texts = probe.read_files()
    initial_code = assemble_program(plan, texts) + "\n"
    leaderboard = getattr(agent, "leaderboard", None)
    records = leaderboard.all_records() if leaderboard is not None else []
    declared = dict(agent.config_task.get("baselines") or {})
    root = resolve_root_score(
        records=records,
        declared=declared,
        task_dir=Path(agent.project_root) / "tasks" / agent.task_name,
        texts=texts,
        scoring=scoring,
        apply_edit_ops=getattr(agent, "_apply_edit_ops", None),
    )
    reference = strongest_baseline(scoring, baseline_rows(records, set(declared)))
    if settings.gpu_budget_seconds <= 0:
        raise ValueError("the search needs a positive --gpu-budget-seconds")
    tools.max_tests = 1
    evaluator = SlotEvaluator(
        tools=tools,
        plan=plan,
        scoring=scoring,
        run_logger=run_logger,
        initial_code=initial_code,
    )
    agent.evaluator = evaluator
    lab = build_lab(agent, plan, texts, reference, declared, run_dir)
    search = ProbeSearch(
        caller=ToolCaller(
            agent.llm_client,
            log_path=run_dir / "llm_calls.jsonl",
            log_prompts=settings.log_prompts,
        ),
        evaluator=evaluator,
        scoring=scoring,
        reference=reference,
        context=TaskContext(
            description=(
                problem_description(task_prompt, plan, agent.task_name).rstrip()
                + "\n\n"
                + novelty_rules()
            ),
            surroundings=plan_context(plan, texts),
            program=initial_code,
            settings=[
                str(name) for name in getattr(scoring.spec, "settings", {}) or {}
            ],
            multi_region=plan.multi,
        ),
        settings=settings,
        lab=lab,
        baselines=baseline_rows(records, set(declared)),
        full_scoring=load_visible_score_spec(
            agent.project_root,
            agent.task_name,
            {k: v for k, v in agent.config_task.items() if k != "test_cmds"},
        ),
        evidence_params=load_evidence(settings.evidence, agent.task_name),
        state_path=state_path,
    )
    print(
        f"[reprise] {agent.task_name}: {len(plan.slots)} region(s) "
        f"({plan.describe()}); reference {reference.source} "
        f"({format_score(reference.total)}), root {root.source}; budget "
        f"{settings.gpu_budget_seconds:.0f} GPU-s, {settings.probe_slots} slot(s)",
        flush=True,
    )

    started = time.monotonic()
    error: str | None = None
    try:
        search.run()
    except KeyboardInterrupt:
        print("[reprise] stopped early; submitting the best candidate so far")
        error = "interrupted"
        evaluator.stop()
    except Exception as exc:  # noqa: BLE001 - a failing search must not cost the task its row
        traceback.print_exc()
        error = f"{type(exc).__name__}: {exc}"
    best = finalize_submission(evaluator, tools)
    evaluator.stop()
    search.save()
    extra = {
        "max_tests": tools.max_tests,
        "waves": search.waves,
        "reference": asdict(reference),
        "root": {"score": root.score, "source": root.source},
        "rejected_before_testing": evaluator.rejected_total,
        "baseline_fallback_tested": any(
            c.program_id == BASELINE_FALLBACK_ID for c in evaluator.candidates
        ),
        "evaluations": len(evaluator.candidates),
        "ideas": search.summary(),
        "insight": search.insight,
        "best": None
        if best is None
        else {
            "test": best.test_index,
            "program_id": best.program_id,
            "score": best.score,
        },
        "llm": asdict(search.caller.stats),
        "timing": {
            "run_seconds": round(time.monotonic() - started, 1),
            "test_seconds": round(sum(evaluator.test_seconds), 1),
        },
        "search": search.search_summary(),
    }
    print(
        f"[reprise] best: {extra['best']} after {extra['evaluations']} eval(s)",
        flush=True,
    )
    agent._write_run_summary(extra=extra, error=error)
    return {
        "steps": len(evaluator.candidates),
        "tests": tools.test_count,
        "done": bool(tools.done),
        AGENT_LABEL: extra,
    }


def load_agent_class() -> type:
    """``RepriseAgent``, built once ``mlsbench`` is importable: ``BaseAgent`` gives it
    the workspace setup, tools, leaderboard, prompt and run summary MLS-Bench's own
    agent has, and only exists on the import path inside a run's MLS-Bench tree."""
    base_agent = importlib.import_module("mlsbench.agent.base").BaseAgent

    class RepriseAgent(base_agent):
        agent_label = AGENT_LABEL

        def __init__(
            self,
            task_name: str,
            global_config: dict,
            workspace_root: str | None = None,
            *,
            settings: RepriseSettings | None = None,
            llm_client: Any = None,
        ) -> None:
            super().__init__(task_name, global_config, workspace_root)
            self.settings = settings or RepriseSettings()
            self.llm_client = llm_client
            self.plan = resolve_edit_plan(self.config_edit, task_name)
            self.evaluator: SlotEvaluator | None = None

        def build_initial_prompt(self) -> str:
            board = self.leaderboard
            self.leaderboard = LabelLookupBoard(board)
            try:
                return super().build_initial_prompt()
            finally:
                self.leaderboard = board

        def get_action(self, _messages: list) -> dict | None:
            raise NotImplementedError(
                "the search drives this agent; there is no tool loop"
            )

        def request_stop(self) -> None:
            if self.evaluator is not None:
                self.evaluator.stop()

        def run(self, resume: bool = False) -> dict:
            return run_agent(self)

    return RepriseAgent


def build_model_client(global_config: Mapping[str, Any]) -> Any:
    """MLS-Bench's own client for the run's model, as the interactive agent gets it,
    sending its requests the way the paper's runs did (``endpoint``)."""
    options = request_options(global_config)
    client = importlib.import_module("mlsbench.agent.models").build_client(
        dict(global_config)
    )
    apply_request_options(client, options)
    return client


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reprise",
        description="Run Reprise as the agent of one MLS-Bench task.",
    )
    parser.add_argument("task", help="task name (directory under tasks/)")
    parser.add_argument(
        "--model", required=True, help="the run's model, as MLS-Bench names it"
    )
    parser.add_argument(
        "--config", required=True, type=Path, help="MLS-Bench runtime config (YAML)"
    )
    parser.add_argument("--workspace", default=None, help="override the workspace root")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument(
        "--gpu-budget-seconds",
        type=float,
        default=0.0,
        help="GPU seconds for the whole run, the final test included",
    )
    parser.add_argument(
        "--unit-seconds",
        action="append",
        default=[],
        metavar="LABEL=SECONDS",
        help="wall-clock seconds of one full-data run of a test command, before its "
        "GPU count (compute) is applied; once per label",
    )
    parser.add_argument(
        "--probe-noise",
        type=float,
        default=0.5,
        help="SD of one run's accuracy, in points, on a setting without its own",
    )
    parser.add_argument(
        "--probe-noise-setting",
        action="append",
        default=[],
        metavar="SETTING=SD",
        help="one setting's seed noise, in place of --probe-noise there (repeatable)",
    )
    parser.add_argument(
        "--probe-held-out-runs",
        action="store_true",
        help="run the held-out settings too once a candidate has every visible one "
        "(ignored under hide_hidden)",
    )
    parser.add_argument(
        "--evidence",
        default="hand",
        help="the measurement model's reliability parameters: a JSON of fitted "
        "parameters keyed by task, or 'hand' for the hand-set ones",
    )
    parser.add_argument(
        "--probe-slots",
        type=int,
        default=RepriseSettings.probe_slots,
        help="runs kept going at once; a slot is refilled as soon as its run ends",
    )
    parser.add_argument(
        "--llm-workers",
        type=int,
        default=RepriseSettings.llm_workers,
        help="model requests that may run at once beside the runs",
    )
    parser.add_argument(
        "--log-prompts",
        action="store_true",
        help="write each model request's prompt into llm_calls.jsonl next to its reply",
    )
    return parser


def parse_unit_seconds(items: Sequence[str]) -> dict[str, float]:
    """``LABEL=SECONDS`` pairs; raises ValueError on anything else."""
    out: dict[str, float] = {}
    for item in items:
        label, sep, seconds = item.partition("=")
        if not label or not sep:
            raise ValueError(f"expected LABEL=SECONDS, got {item!r}")
        out[label] = float(seconds)
    return out


def check_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Refuse flag values the agent cannot run, through ``parser.error``."""
    if args.gpu_budget_seconds <= 0:
        parser.error("--gpu-budget-seconds must be positive")
    if args.probe_slots < 1 or args.llm_workers < 1:
        parser.error("--probe-slots and --llm-workers must be at least 1")


def settings_from_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> RepriseSettings:
    """The run's settings from its checked flags."""
    try:
        unit_seconds = parse_unit_seconds(args.unit_seconds)
    except ValueError as exc:
        parser.error(f"--unit-seconds: {exc}")
    try:
        noise_by_setting = parse_unit_seconds(args.probe_noise_setting)
    except ValueError as exc:
        parser.error(f"--probe-noise-setting: {exc}")
    return RepriseSettings(
        gpu_budget_seconds=args.gpu_budget_seconds,
        unit_seconds=unit_seconds,
        probe_noise=args.probe_noise,
        probe_noise_by_setting=noise_by_setting,
        probe_held_out_runs=args.probe_held_out_runs,
        evidence=args.evidence,
        probe_slots=args.probe_slots,
        llm_workers=args.llm_workers,
        log_prompts=args.log_prompts,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    check_args(parser, args)
    settings = settings_from_args(parser, args)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    global_config = load_global_config(
        args.config, model=args.model, verbose=args.verbose
    )
    try:
        client = build_model_client(global_config)
    except Exception as exc:  # noqa: BLE001 - checked before any workspace is set up
        print(f"ERROR: no MLS-Bench client for {args.model!r}: {exc}", file=sys.stderr)
        return 2
    agent = load_agent_class()(
        task_name=args.task,
        global_config=global_config,
        workspace_root=args.workspace,
        settings=settings,
        llm_client=client,
    )
    install_stop_signal(agent)
    summary = agent.run()
    print(f"\n[done] Summary: {json.dumps(summary, default=str)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
