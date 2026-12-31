# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""How each chat-completions request leaves for the model endpoint.

The paper's runs (§5.1) reached their model through a forwarder that changed every
request MLS-Bench's OpenAI-compatible client made: it sent the bare model id (no
``<provider>/`` routing prefix), dropped ``tool_choice`` (the client asks for
"required"; the endpoint accepted only the default), and set ``max_tokens`` to 32000
when the request named no limit, since hidden reasoning counts against it. These
options reproduce that with no forwarder. They are read from the ``request`` mapping
of the runtime config; a missing key takes the paper's value.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

logger: logging.Logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RequestOptions:
    strip_provider_prefix: bool = True
    drop_tool_choice: bool = True
    default_max_tokens: int = 32000
    """0 leaves a request with no limit as it is."""


def request_options(global_config: Mapping[str, Any]) -> RequestOptions:
    """The runtime config's ``request`` mapping, the paper's values where unset."""
    given = dict(global_config.get("request") or {})
    unknown = set(given) - set(RequestOptions.__dataclass_fields__)
    if unknown:
        raise ValueError(f"unknown request option(s): {sorted(unknown)}")
    return RequestOptions(
        strip_provider_prefix=bool(given.get("strip_provider_prefix", True)),
        drop_tool_choice=bool(given.get("drop_tool_choice", True)),
        default_max_tokens=int(given.get("default_max_tokens", 32000)),
    )


def rewrite_request(
    kwargs: Mapping[str, Any], options: RequestOptions
) -> dict[str, Any]:
    """The keyword arguments of one ``chat.completions.create`` call as sent.

    ``extra_body`` is merged into the request body by the SDK, so a limit or a
    ``tool_choice`` there counts as one in the request.
    """
    out = dict(kwargs)
    extra = dict(out.get("extra_body") or {})
    model = str(out.get("model", ""))
    if options.strip_provider_prefix and "/" in model:
        out["model"] = model.split("/", 1)[1]
    if options.drop_tool_choice:
        out.pop("tool_choice", None)
        if "tool_choice" in extra:
            extra.pop("tool_choice")
            out["extra_body"] = extra
    limits = ("max_tokens", "max_completion_tokens")
    if options.default_max_tokens and not any(
        out.get(k) or extra.get(k) for k in limits
    ):
        out["max_tokens"] = options.default_max_tokens
    return out


def apply_request_options(client: Any, options: RequestOptions) -> None:
    """Route ``client``'s chat-completions calls through ``rewrite_request``.

    Only MLS-Bench's OpenAI-compatible client makes such calls; any other client
    is left as it is.
    """
    completions = getattr(
        getattr(getattr(client, "client", None), "chat", None), "completions", None
    )
    create: Callable[..., Any] | None = getattr(completions, "create", None)
    if completions is None or create is None:
        logger.warning(
            "%s makes no chat-completions calls; request options not applied",
            type(client).__name__,
        )
        return

    def send(**kwargs: Any) -> Any:
        return create(**rewrite_request(kwargs, options))

    completions.create = send
