# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Regression check on one full controlled stream (the `make smoke` stream).

The stream uses no LLM, so it is fully determined by the seed and the shipped
effect table. Any change to the mechanism or the replay environment that
alters a single episode record changes the digest.
"""

import hashlib
import json
import unittest

from decmem.agents.loop import run_stream
from decmem.agents.roles import EngineerAgent, ResearcherAgent
from decmem.attribution.attributor import ProbeAttributor
from decmem.memory.dec_mem import build_decmem
from decmem.metrics import summarise
from decmem.tasks.environment import ResearchEnv
from decmem.tasks.replay import TABLE

SMOKE_EPISODES_SHA256 = (
    "830b9dfaa4e70c4f208c05fe52e6ddbf08759d68af02cd9f2875dcb3553bd501"
)


@unittest.skipUnless(TABLE.exists(), "data/effect_table.csv is not in this release")
class SmokeStreamTest(unittest.TestCase):
    def test_smoke_stream_is_unchanged(self) -> None:
        env = ResearchEnv(seed=0, fault_rate=0.30)
        rec = run_stream(
            env=env,
            memory=build_decmem(
                all_interventions=env.candidate_interventions(env.tasks[0])
            ),
            attributor=ProbeAttributor(env, beta=3.0, gamma=0.02),
            researcher=ResearcherAgent(None, seed=0),
            engineer=EngineerAgent(None, seed=0, default_budget="sm"),
            n_episodes=30,
            memory_name="decmem",
            model_name="none",
            seed=0,
            progress=False,
        )
        blob = "".join(json.dumps(e.to_json()) + "\n" for e in rec.episodes)
        self.assertEqual(
            hashlib.sha256(blob.encode()).hexdigest(), SMOKE_EPISODES_SHA256
        )
        s = summarise(rec)
        self.assertEqual((s["n_at_risk"], s["n_locked"], s["n_negative"]), (4, 4, 21))
        self.assertAlmostEqual(s["cumulative_gain"], 0.8585434273937474, places=12)
        self.assertAlmostEqual(s["attr_macro_f1"], 0.37884615384615383, places=12)
