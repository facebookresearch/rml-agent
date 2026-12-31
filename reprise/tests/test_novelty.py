# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest

from reprise.novelty import novelty_rules, same_program, tokens

# A stand-in with the layout of MLS-Bench's agent system prompt.
PROMPT = """\
You are a test agent. Your goal is to try a new idea.

What counts as a good contribution:
- A new rule

What does NOT count:
- A larger model (a per-task parameter cap is enforced before each test)
- Tuning

Parameter count is capped (enforced before each test).

IMPORTANT workflow:
1. Edit, then test.
"""


class NoveltyTest(unittest.TestCase):
    def test_the_rules_are_cut_from_the_system_prompt(self) -> None:
        self.assertEqual(
            novelty_rules(PROMPT),
            "# What counts as a contribution\n\n"
            "Your goal is to try a new idea.\n\n"
            "What counts as a good contribution:\n- A new rule\n\n"
            "What does NOT count:\n- A larger model\n- Tuning\n",
        )

    def test_the_parameter_cap_our_harness_does_not_enforce_is_left_out(self) -> None:
        rules = novelty_rules(PROMPT)
        self.assertNotIn("parameter cap", rules)
        self.assertNotIn("Parameter count", rules)
        self.assertNotIn("IMPORTANT workflow", rules)


class TokensTest(unittest.TestCase):
    def test_constants_comments_and_docstrings_are_masked(self) -> None:
        a = 'def f(x):\n    """Scale."""\n    return x * 2  # double\n'
        b = "def f(x):\n    return x * 3.5\n"
        self.assertEqual(tokens(a), tokens(b))
        self.assertIn("<num>", tokens(b))
        self.assertNotEqual(tokens(b), tokens("def f(x):\n    return x + 3.5\n"))


class SameProgramTest(unittest.TestCase):
    def test_layout_only_differences_are_the_same_program(self) -> None:
        a = "def f(x):\n    return  x + 1  # add\n"
        b = "def f(x):\n        return x+1\n"
        self.assertTrue(same_program(a, b))

    def test_whitespace_inside_a_string_is_not_layout(self) -> None:
        self.assertFalse(same_program('x = "a  b"\n', 'x = "a b"\n'))
        self.assertFalse(same_program('x = "p\tq"\n', 'x = "p q"\n'))

    def test_different_constants_are_not_the_same_program(self) -> None:
        self.assertFalse(same_program("x = 2\n", "x = 3\n"))

    def test_moving_a_step_out_of_a_loop_is_not_layout(self) -> None:
        inside = (
            "def forward(x):\n"
            "    for _ in range(2):\n"
            "        x = x * 2\n"
            "        x = x + 1\n"
            "    return x\n"
        )
        outside = inside.replace("        x = x + 1", "    x = x + 1")
        self.assertFalse(same_program(inside, outside))
