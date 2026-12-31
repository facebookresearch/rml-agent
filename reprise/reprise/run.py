# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Run REPRISE on one MLS-Bench task on this machine.

    python -m reprise.run search --mlsbench PATH --task TASK \
        --base-url http://localhost:8000/v1 --model MODEL \
        --gpu-budget-seconds B [--unit-seconds LABEL=S ...] [--anchors CSV] [--dry-run]

``search`` writes the MLS-Bench runtime config, starts MLS-Bench's local GPU
scheduler, and runs ``reprise.cli`` with the task settings given on the command line;
a setting left out keeps ``reprise.cli``'s default. The agent reads the task's own
leaderboard, or ``--anchors`` in its place. The run directory gets the settings and
the agent command (``run.json``), the leaderboard and the agent's logs, and the
leaderboard's score by MLS-Bench's scorer against its baselines, or the anchors'
(``score/score.json``). The MLS-Bench checkout's task files are restored afterwards.

The model is any OpenAI-compatible chat-completions endpoint; the API key is read
from an environment variable when MLS-Bench builds its client, and never written to
disk. ``--dry-run`` prints the config and the agent command and starts nothing.
"""

from __future__ import annotations

import argparse
import copy
import csv
import dataclasses
import importlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .cli import check_args, parse_unit_seconds
from .state import RepriseSettings

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
"""The project checkout, which the agent process imports ``reprise`` from."""
SCHEDULER_START_SECONDS = 120
DEFAULT_THINKING: dict[str, Any] = {
    "enabled": True,
    "reasoning_effort": "high",
    "budget_tokens": 10000,
}
"""The runtime config's thinking settings. MLS-Bench's client turns them into request
fields only for the model families it recognizes by name."""
DEFAULT_REQUEST: dict[str, Any] = {
    "strip_provider_prefix": True,
    "drop_tool_choice": True,
    "default_max_tokens": 32000,
}
"""How each request is sent (``reprise.endpoint``)."""


@dataclass(frozen=True)
class TaskSettings:
    """A run's task settings, passed through to ``reprise.cli``."""

    gpu_budget_seconds: float
    probe_noise: float
    probe_noise_setting: dict[str, float]
    unit_seconds: dict[str, float]
    probe_held_out_runs: bool
    evidence: str
    probe_slots: int
    llm_workers: int
    log_prompts: bool


def task_settings(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> TaskSettings:
    """The settings ``search``'s flags give, refused through ``parser.error`` where
    ``reprise.cli`` would refuse them; a relative ``--evidence`` path is read from the
    current directory."""
    check_args(parser, args)
    try:
        unit_seconds = parse_unit_seconds(args.unit_seconds)
    except ValueError as exc:
        parser.error(f"--unit-seconds: {exc}")
    try:
        noise_by_setting = parse_unit_seconds(args.probe_noise_setting)
    except ValueError as exc:
        parser.error(f"--probe-noise-setting: {exc}")
    evidence = args.evidence
    if evidence != "hand":
        path = Path(evidence).resolve()
        if not path.is_file():
            parser.error(f"--evidence: no file {path}")
        evidence = str(path)
    return TaskSettings(
        gpu_budget_seconds=args.gpu_budget_seconds,
        probe_noise=args.probe_noise,
        probe_noise_setting=noise_by_setting,
        unit_seconds=unit_seconds,
        probe_held_out_runs=args.probe_held_out_runs,
        evidence=evidence,
        probe_slots=args.probe_slots,
        llm_workers=args.llm_workers,
        log_prompts=args.log_prompts,
    )


def number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def agent_flags(settings: TaskSettings) -> list[str]:
    """``reprise.cli``'s flags for a search run with ``settings``."""
    flags = ["--gpu-budget-seconds", number(settings.gpu_budget_seconds)]
    flags += ["--probe-noise", number(settings.probe_noise)]
    for name, sd in settings.probe_noise_setting.items():
        flags += ["--probe-noise-setting", f"{name}={number(sd)}"]
    for label, seconds in settings.unit_seconds.items():
        flags += ["--unit-seconds", f"{label}={number(seconds)}"]
    if settings.probe_held_out_runs:
        flags.append("--probe-held-out-runs")
    flags += ["--evidence", settings.evidence]
    flags += ["--probe-slots", str(settings.probe_slots)]
    flags += ["--llm-workers", str(settings.llm_workers)]
    if settings.log_prompts:
        flags.append("--log-prompts")
    return flags


def cli_command(task: str, model: str, config: Path, flags: Sequence[str]) -> list[str]:
    return [
        sys.executable,
        "-m",
        "reprise.cli",
        task,
        "--model",
        model,
        "--config",
        str(config),
        *flags,
    ]


def merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """``override`` over ``base``, mappings merged key by key."""
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def agent_config(
    bench: Path,
    *,
    provider: str,
    base_url: str,
    api_key_env: str,
    data_root: Path | None,
    conda_prefix: str,
) -> dict[str, Any]:
    """The MLS-Bench runtime config of a run: the local runtime, task seed 42, the
    default thinking and request settings, and the endpoint as ``provider``."""
    config: dict[str, Any] = {
        "max_steps": 20,
        "max_tests": 3,
        "save_path": str(bench / "runs"),
        "data_root": str(data_root or bench / "vendor" / "data"),
        "seeds": [42],
        "container_runtime": "local",
        "compute_scale": 1.0,
        "thinking": dict(DEFAULT_THINKING),
        "request": dict(DEFAULT_REQUEST),
        "providers": {
            provider: {
                "base_url": base_url,
                "api_key": f"${{{api_key_env}}}" if api_key_env else "",
            }
        },
    }
    if conda_prefix:
        config["conda_prefix"] = conda_prefix
    return config


def run_env(bench: Path, out: Path) -> dict[str, str]:
    """What the agent and the scheduler get on top of this environment: MLS-Bench
    and this package importable, the run's own scheduler directory, and a log label
    of its own, so its logs do not mix with another run's in the checkout."""
    path = [str(bench / "src"), str(PROJECT_ROOT)]
    if os.environ.get("PYTHONPATH"):
        path.append(os.environ["PYTHONPATH"])
    return {
        "PYTHONPATH": os.pathsep.join(path),
        "MLSBENCH_SCHEDULER_DIR": str(out / "scheduler"),
        "MLSBENCH_LOG_LABEL": f"reprise-{out.parent.name}-{out.name}",
    }


def mlsbench(bench: Path, module: str) -> Any:
    """A module of the MLS-Bench checkout at ``bench``."""
    src = str(bench / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    return importlib.import_module(module)


@contextmanager
def task_files(bench: Path, task: str, anchors: Path | None) -> Iterator[None]:
    """The task's leaderboard, replaced by ``anchors`` when given, with its
    write-ahead log, which would write earlier rows back, set aside; both restored
    on exit."""
    board = bench / "tasks" / task / "leaderboard.csv"
    saved = board.read_bytes()
    wal = Path(
        mlsbench(bench, "mlsbench.agent.leaderboard").Leaderboard(board)._wal_path
    )
    saved_wal = wal.read_bytes() if wal.exists() else None
    try:
        if anchors is not None:
            board.write_text(anchors.read_text())
        wal.unlink(missing_ok=True)
        yield
    finally:
        board.write_bytes(saved)
        if saved_wal is None:
            wal.unlink(missing_ok=True)
        else:
            wal.write_bytes(saved_wal)


@contextmanager
def scheduler(
    bench: Path, env: Mapping[str, str], gpus: str, log: Path
) -> Iterator[None]:
    """MLS-Bench's local GPU scheduler as a daemon, with ``--ignore-busy`` (no check
    for other processes' GPU memory)."""
    sched_dir = Path(env["MLSBENCH_SCHEDULER_DIR"])
    sched_dir.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "mlsbench.scheduler", "start", "--daemon"]
    command += ["--ignore-busy", *(["--gpus", gpus] if gpus else [])]
    with log.open("w") as out:
        proc = subprocess.Popen(
            command, cwd=bench, env=dict(env), stdout=out, stderr=subprocess.STDOUT
        )
    try:
        pid_file = sched_dir / "scheduler.pid"
        deadline = time.monotonic() + SCHEDULER_START_SECONDS
        while not (pid_file.is_file() and pid_file.read_text().strip()):
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"MLS-Bench's scheduler did not start; see {log}")
            time.sleep(1)
        yield
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


def run_agent(command: Sequence[str], bench: Path, env: Mapping[str, str]) -> int:
    """The agent's exit status. On Ctrl-C the agent gets the interrupt too, submits
    its best candidate and exits, so wait for it."""
    proc = subprocess.Popen(list(command), cwd=bench, env=dict(env))
    try:
        return proc.wait()
    except KeyboardInterrupt:
        return proc.wait()


def score_board(
    bench: Path, task: str, anchors: Path | None, board: Path
) -> list[dict]:
    """MLS-Bench's scores of ``board``'s agent rows against the baselines of
    ``anchors``, else of ``board`` itself, on a copy of the task directory
    (``evaluate_task`` reads ``leaderboard.csv``)."""
    evaluate = mlsbench(bench, "mlsbench.scoring.evaluate")

    def rows(path: Path, baselines: bool) -> list[dict[str, str]]:
        with path.open(newline="") as f:
            return [
                r
                for r in csv.DictReader(f)
                if r.get("model", "").startswith("baseline:") == baselines
            ]

    merged = rows(anchors or board, True) + rows(board, False)
    fields: list[str] = []
    for r in merged:
        fields += [k for k in r if k not in fields]
    with tempfile.TemporaryDirectory() as tmp:
        copy_dir = Path(tmp) / task
        shutil.copytree(
            bench / "tasks" / task,
            copy_dir,
            ignore=shutil.ignore_patterns("leaderboard*"),
        )
        with (copy_dir / "leaderboard.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(merged)
        results = evaluate.evaluate_task(task, tasks_dir=Path(tmp))
        return [dataclasses.asdict(r) for r in results]


def test_logs(messages: Path) -> str:
    """The directory, under the task's logs, of the run's test outputs: the
    ``exp_name`` of the run log's ``_meta`` line ("" when there is none)."""
    if not messages.is_file():
        return ""
    for line in messages.read_text().splitlines():
        if '"_meta"' not in line:
            continue
        meta = json.loads(line)
        if meta.get("role") == "_meta" and meta.get("exp_name"):
            return str(meta["exp_name"])
    return ""


def collect(
    bench: Path, task: str, model: str, label: str, anchors: Path | None, out: Path
) -> None:
    """The run's leaderboard, agent logs, test logs and score, copied into ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    board = out / "leaderboard.csv"
    shutil.copyfile(bench / "tasks" / task / "leaderboard.csv", board)
    agent = bench / "logs" / task / f"{model}__{label}" / "agent"
    if agent.is_dir():
        shutil.copytree(agent, out / "agent", dirs_exist_ok=True)
        tests = test_logs(agent / "messages.jsonl")
        if tests and (bench / "logs" / task / tests).is_dir():
            shutil.copytree(bench / "logs" / task / tests, out / "logs")
    scores = score_board(bench, task, anchors, board)
    (out / "score").mkdir(exist_ok=True)
    (out / "score" / "score.json").write_text(json.dumps(scores, indent=1) + "\n")
    for r in scores:
        print(f"[reprise.run] {r['model']}: score {r['score']:.4f}", flush=True)


def execute(
    *,
    bench: Path,
    task: str,
    model: str,
    command: Sequence[str],
    out: Path,
    gpus: str,
    anchors: Path | None = None,
) -> int:
    """One agent process on the checkout, with its scheduler, task files and
    collection around it."""
    check_checkout(bench, task)
    extra = run_env(bench, out)
    env = {**os.environ, **extra}
    out.mkdir(parents=True, exist_ok=True)
    with task_files(bench, task, anchors):
        try:
            with scheduler(bench, env, gpus, out / "scheduler.log"):
                status = run_agent(command, bench, env)
        finally:
            collect(bench, task, model, extra["MLSBENCH_LOG_LABEL"], anchors, out)
    print(f"[reprise.run] agent exited {status}; results in {out}", flush=True)
    return status


def check_checkout(bench: Path, task: str) -> None:
    if not (bench / "src" / "mlsbench").is_dir():
        raise SystemExit(f"{bench} is not an MLS-Bench checkout (no src/mlsbench)")
    if not (bench / "tasks" / task / "config.json").is_file():
        raise SystemExit(f"{bench} has no task {task!r}")


def show(
    command: Sequence[str], config: Mapping[str, Any], bench: Path, out: Path
) -> None:
    """``--dry-run``'s output: the runtime config, then the agent command with the
    variables it would get on top of this environment."""
    print("# MLS-Bench runtime config")
    print(yaml.safe_dump(dict(config), sort_keys=False).rstrip())
    print(f"# agent command, run in {bench} with")
    for name, value in run_env(bench, out).items():
        print(f"#   {name}={value}")
    print(shlex.join(command))


def search(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    bench = Path(args.mlsbench).resolve()
    settings = task_settings(parser, args)
    anchors = Path(args.anchors).resolve() if args.anchors else None
    if anchors is not None and not anchors.is_file():
        parser.error(f"--anchors: no file {anchors}")
    run_dir = Path(
        args.run_dir
        or Path("runs")
        / args.task
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    ).resolve()
    model = f"{args.provider}/{args.model}"
    config = agent_config(
        bench,
        provider=args.provider,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        data_root=Path(args.data_root).resolve() if args.data_root else None,
        conda_prefix=args.conda_prefix,
    )
    if args.config_overrides:
        config = merge(config, yaml.safe_load(Path(args.config_overrides).read_text()))
    config_path = run_dir / "agent.yaml"
    command = cli_command(args.task, model, config_path, agent_flags(settings))
    if args.dry_run:
        if anchors is not None:
            print(f"# the task's leaderboard replaced by {anchors} for the run")
        show(command, config, bench, run_dir / "search")
        return 0
    run_dir.mkdir(parents=True, exist_ok=False)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    record = {
        "task": args.task,
        "model": model,
        "mlsbench": str(bench),
        "anchors": None if anchors is None else str(anchors),
        "settings": dataclasses.asdict(settings),
        "command": command,
    }
    (run_dir / "run.json").write_text(json.dumps(record, indent=1) + "\n")
    return execute(
        bench=bench,
        task=args.task,
        model=model,
        command=command,
        out=run_dir / "search",
        gpus=args.gpus,
        anchors=anchors,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reprise.run",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="action", required=True)
    s = sub.add_parser("search", help="one REPRISE run on a task")
    s.add_argument("--mlsbench", required=True, help="path to an MLS-Bench checkout")
    s.add_argument("--task", required=True, help="task name (directory under tasks/)")
    s.add_argument(
        "--base-url", required=True, help="OpenAI-compatible endpoint, e.g. .../v1"
    )
    s.add_argument("--model", required=True, help="the endpoint's model id")
    s.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="environment variable holding the endpoint's API key ('' for none)",
    )
    s.add_argument(
        "--provider",
        default="local",
        help="MLS-Bench routes <provider>/<model> to this config entry",
    )
    s.add_argument("--run-dir", help="default: runs/<task>/<UTC time>")
    s.add_argument(
        "--anchors",
        metavar="CSV",
        help="a leaderboard the agent reads and the run is scored against, in place "
        "of the task's own for the run",
    )
    s.add_argument("--data-root", help="MLS-Bench data root (default: its vendor/data)")
    s.add_argument(
        "--conda-prefix",
        default=os.environ.get("CONDA_PREFIX", ""),
        help="conda env the task scripts run in (default: $CONDA_PREFIX)",
    )
    s.add_argument(
        "--config-overrides",
        help="YAML merged over the generated runtime config (e.g. request options)",
    )
    s.add_argument("--gpus", default="", help="GPU indices for the scheduler")
    s.add_argument("--dry-run", action="store_true", help="print, start nothing")
    group = s.add_argument_group("task settings, passed to reprise.cli")
    group.add_argument(
        "--gpu-budget-seconds",
        type=float,
        required=True,
        metavar="SECONDS",
        help="GPU seconds for the whole run, the final test included",
    )
    group.add_argument(
        "--unit-seconds",
        action="append",
        default=[],
        metavar="LABEL=SECONDS",
        help="wall-clock seconds of one full-data run of a test command, before its "
        "GPU count (compute) is applied; once per label (default: the command's time "
        "limit)",
    )
    group.add_argument(
        "--probe-noise",
        type=float,
        default=RepriseSettings.probe_noise,
        metavar="SD",
        help="SD of one run's accuracy, in points, on a setting without its own "
        "(default: %(default)s)",
    )
    group.add_argument(
        "--probe-noise-setting",
        action="append",
        default=[],
        metavar="SETTING=SD",
        help="one setting's seed noise, in place of --probe-noise there (repeatable)",
    )
    group.add_argument(
        "--probe-held-out-runs",
        action="store_true",
        help="run the held-out settings too once a candidate has every visible one "
        "(ignored under hide_hidden)",
    )
    group.add_argument(
        "--evidence",
        default=RepriseSettings.evidence,
        metavar="PARAMS.json",
        help="the measurement model's reliability parameters: a JSON of fitted "
        "parameters keyed by task, or 'hand' for the hand-set ones "
        "(default: %(default)s)",
    )
    group.add_argument(
        "--probe-slots",
        type=int,
        default=RepriseSettings.probe_slots,
        metavar="N",
        help="runs kept going at once; a slot is refilled as soon as its run ends "
        "(default: %(default)s)",
    )
    group.add_argument(
        "--llm-workers",
        type=int,
        default=RepriseSettings.llm_workers,
        metavar="N",
        help="model requests that may run at once beside the runs "
        "(default: %(default)s)",
    )
    group.add_argument(
        "--log-prompts",
        action="store_true",
        help="write each model request's prompt into llm_calls.jsonl next to its reply",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    return search(parser, parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
