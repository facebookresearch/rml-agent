# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import Any

from reprise.endpoint import (
    apply_request_options,
    request_options,
    RequestOptions,
    rewrite_request,
)

REQUEST = {
    "model": "local/org/model-7b",
    "messages": [],
    "tools": [],
    "tool_choice": "required",
}


class RewriteTest(unittest.TestCase):
    def test_the_paper_runs_requests(self) -> None:
        sent = rewrite_request(REQUEST, request_options({}))
        self.assertEqual(sent["model"], "org/model-7b")
        self.assertNotIn("tool_choice", sent)
        self.assertEqual(sent["max_tokens"], 32000)
        self.assertEqual(REQUEST["tool_choice"], "required")

    def test_a_limit_the_request_names_is_kept(self) -> None:
        options = request_options({})
        self.assertEqual(
            rewrite_request({**REQUEST, "max_tokens": 16000}, options)["max_tokens"],
            16000,
        )
        sent = rewrite_request(
            {**REQUEST, "extra_body": {"max_completion_tokens": 8000}}, options
        )
        self.assertNotIn("max_tokens", sent)

    def test_a_tool_choice_in_the_extra_body_is_dropped_too(self) -> None:
        sent = rewrite_request(
            {**REQUEST, "extra_body": {"tool_choice": "required", "x": 1}},
            request_options({}),
        )
        self.assertEqual(sent["extra_body"], {"x": 1})

    def test_each_rewrite_can_be_turned_off(self) -> None:
        options = request_options(
            {
                "request": {
                    "strip_provider_prefix": False,
                    "drop_tool_choice": False,
                    "default_max_tokens": 0,
                }
            }
        )
        self.assertEqual(rewrite_request(REQUEST, options), REQUEST)

    def test_an_unknown_option_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            request_options({"request": {"max_tokens": 1}})


class ApplyTest(unittest.TestCase):
    def test_the_client_sends_rewritten_requests(self) -> None:
        sent: list[dict[str, Any]] = []

        def create(**kwargs: Any) -> str:
            sent.append(kwargs)
            return "reply"

        client = SimpleNamespace(
            client=SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=create))
            )
        )
        apply_request_options(client, RequestOptions())
        self.assertEqual(client.client.chat.completions.create(**REQUEST), "reply")
        self.assertEqual(sent[0]["model"], "org/model-7b")
        self.assertNotIn("tool_choice", sent[0])

    def test_a_client_without_chat_completions_is_left_alone(self) -> None:
        client = SimpleNamespace(call=lambda: None)
        apply_request_options(client, RequestOptions())
        self.assertEqual(vars(client).keys(), {"call"})
