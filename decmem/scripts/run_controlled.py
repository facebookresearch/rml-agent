#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Controlled R&D evaluation driver for DEC-MEM.

    python scripts/run_controlled.py --config configs/experiments/smoke.yaml --offline
    python scripts/run_controlled.py --config configs/experiments/repro_check.yaml

Runs one stream per (model, seed) in the config and writes, into
`<results>/<config name>/`, one `.episodes.jsonl` of per-episode records and one
`.summary.json` of stream-level metrics per stream, plus a `summary.csv` over
all streams. Re-running with the same config is idempotent: finished streams
are skipped unless --force is passed.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import as_completed, ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from decmem.agents.loop import run_stream  # noqa: E402
from decmem.agents.roles import EngineerAgent, ResearcherAgent  # noqa: E402
from decmem.attribution.attributor import ProbeAttributor  # noqa: E402
from decmem.llm import build_llm  # noqa: E402
from decmem.memory.dec_mem import build_decmem  # noqa: E402
from decmem.metrics import summarise  # noqa: E402
from decmem.tasks.environment import ResearchEnv  # noqa: E402
from decmem.tasks.replay import get_table  # noqa: E402


def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base = cfg.pop("_extends", None)
    if base:
        parent = load_config(str(Path(path).parent / base))
        parent.update(cfg)
        return parent
    return cfg


def stream_id(memory: str, model: str, suite: str, seed: int) -> str:
    return f"{memory}__{model.replace(':', '-')}__{suite}__s{seed}"


def hyperparams(cfg: dict) -> dict:
    return {
        "beta": float(cfg.get("beta", 3.0)),
        "gamma": float(cfg.get("gamma", 0.02)),
        "theta": float(cfg.get("theta", 0.20)),
        "k_scopes": int(cfg.get("k_scopes", 2)),
        "lam": float(cfg.get("lam", 1.0)),
        "n_context": int(cfg.get("n_context", 10)),
        "fault_rate": float(cfg.get("fault_rate", 0.30)),
    }


def run_one(
    combo: tuple[str, int],
    cfg: dict,
    llm_cfg: dict,
    outdir: Path,
    force: bool,
    offline: bool,
) -> dict:
    """Run one stream and write its episode and summary files."""
    model, seed = combo
    hp = hyperparams(cfg)
    sid = stream_id("decmem", model, ResearchEnv.suite, seed)
    ep_path = outdir / f"{sid}.episodes.jsonl"
    summ_path = outdir / f"{sid}.summary.json"
    if ep_path.exists() and summ_path.exists():
        prev = json.loads(summ_path.read_text())
        if not force:
            return prev
        if offline and not prev.get("offline", False):
            print(
                f"  SKIP {sid}: refusing to overwrite a real stream "
                "with offline-stub output"
            )
            return prev

    env = ResearchEnv(seed=seed, fault_rate=hp["fault_rate"])
    all_int = env.candidate_interventions(env.tasks[0])
    llm = build_llm(model, llm_cfg, seed=seed) if model != "none" else None

    memory_obj = build_decmem(
        all_interventions=all_int,
        theta=hp["theta"],
        k_scopes=hp["k_scopes"],
        lam=hp["lam"],
        n_context=hp["n_context"],
    )
    attributor = ProbeAttributor(env, beta=hp["beta"], gamma=hp["gamma"])
    researcher = ResearcherAgent(llm, seed=seed)
    engineer = EngineerAgent(
        llm, seed=seed, default_budget=cfg.get("default_budget", "sm")
    )

    rec = run_stream(
        progress=False,
        env=env,
        memory=memory_obj,
        attributor=attributor,
        researcher=researcher,
        engineer=engineer,
        n_episodes=int(cfg.get("n_episodes", 30)),
        memory_name="decmem",
        model_name=model,
        seed=seed,
        llm=llm,
    )

    with open(ep_path, "w") as f:
        for e in rec.episodes:
            f.write(json.dumps(e.to_json()) + "\n")

    summ = summarise(rec)
    summ["stream_id"] = sid
    summ.update(hp)
    summ["offline"] = bool(offline)
    summ_path.write_text(json.dumps(summ, indent=2))
    return summ


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument(
        "--results",
        default=str(ROOT / "results"),
        help="parent directory; streams go to <results>/<config name>/",
    )
    ap.add_argument("--force", action="store_true", help="re-run finished streams")
    ap.add_argument("--dry-run", action="store_true", help="print the grid and exit")
    ap.add_argument("--limit", type=int, default=0, help="run at most N streams")
    ap.add_argument(
        "--workers",
        type=int,
        default=None,
        help="concurrent streams (default: the config's `workers`, else 8)",
    )
    ap.add_argument(
        "--offline",
        action="store_true",
        help="allow the deterministic LLM stub (smoke test ONLY)",
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    name = cfg["name"]
    outdir = Path(args.results) / name
    outdir.mkdir(parents=True, exist_ok=True)

    if not cfg.get("models"):
        raise SystemExit("the config must list at least one entry under `models`")
    n_ep = int(cfg.get("n_episodes", 30))
    llm_cfg = dict(cfg.get("llm", {}))
    if args.offline:
        llm_cfg["allow_offline"] = True
        print(
            "\n*** OFFLINE STUB: results are plumbing checks, NOT reportable. ***",
            "Every record written is tagged `offline: true`.\n",
            sep="\n",
        )

    grid = list(itertools.product(cfg["models"], cfg["seeds"]))
    if args.limit:
        grid = grid[: args.limit]

    su = get_table().summary()
    print(f"experiment : {name}")
    print(
        f"streams    : {len(grid)}  ({n_ep} episodes each "
        f"= {len(grid) * n_ep} episodes)"
    )
    print(
        f"  suite={ResearchEnv.suite} (MEASURED) tasks={su['tasks']} "
        f"cells={su['cells']} pairs={su['pairs']} "
        f"helpful={su['helpful_pairs']} causes={su['cause_mix']}"
    )
    if args.dry_run:
        for g in grid[:20]:
            print("   ", g)
        if len(grid) > 20:
            print(f"    ... and {len(grid) - 20} more")
        return 0

    rows: list[dict] = []
    t0 = time.time()
    workers = args.workers or int(cfg.get("workers", 8))
    # Request concurrency is bounded by OLLAMA_MAX_INFLIGHT in decmem.llm, not
    # by the number of concurrent streams.
    print(
        f"workers    : {workers} streams, "
        f"max {os.environ.get('OLLAMA_MAX_INFLIGHT', '2')} in-flight requests"
    )

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(run_one, c, cfg, llm_cfg, outdir, args.force, args.offline): c
            for c in grid
        }
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                summ = fu.result()
            except Exception as e:  # noqa: BLE001
                print(
                    f"  [{i}/{len(grid)}] FAILED {futs[fu]}: "
                    f"{type(e).__name__}: {str(e)[:100]}"
                )
                continue
            rows.append(summ)
            f_ = summ.get("fnlr")
            el = time.time() - t0
            print(
                f"  [{i}/{len(grid)}] {summ['stream_id']:<52} "
                f"FNLR={('n/a' if f_ is None else f'{f_:.3f}')} "
                f"gain={summ['cumulative_gain']:.4f} "
                f"attrF1={summ['attr_macro_f1']:.3f}  [{el:.0f}s]"
            )

    df = pd.DataFrame(rows)
    csv_path = outdir / "summary.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nwrote {csv_path}  ({len(df)} streams, {time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
