# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""MLS-Bench's novelty requirement, and code tokens with constants masked.

MLS-Bench asks for a new method only in its own ReAct agent's system prompt, so an
agent given the task description alone would read nothing against submitting a
baseline copied verbatim; the agent appends ``novelty_rules()`` to the description it
reads. ``tokens`` decides which programs are constant variants of one another (§4.3).
"""

from __future__ import annotations

import importlib
import io
import re
import tokenize


def novelty_rules(system_prompt: str | None = None) -> str:
    """The contribution rules of MLS-Bench's agent system prompt, read from the
    installed ``mlsbench`` (``SYSTEM_PROMPT_SCI``) unless ``system_prompt`` is
    given, without the parameter-cap sentences this harness does not enforce."""
    if system_prompt is None:
        system_prompt = importlib.import_module(
            "mlsbench.agent.interactive"
        ).SYSTEM_PROMPT_SCI
    start = system_prompt.index("Your goal is")
    end = system_prompt.index("\n\n", system_prompt.index("What does NOT count:"))
    rules = re.sub(r" \([^)]*parameter cap[^)]*\)", "", system_prompt[start : end + 1])
    return "# What counts as a contribution\n\n" + rules


_LAYOUT = {
    tokenize.COMMENT,
    tokenize.NL,
    tokenize.NEWLINE,
    tokenize.INDENT,
    tokenize.DEDENT,
    tokenize.ENCODING,
    tokenize.ENDMARKER,
}


def tokens(code: str) -> list[str]:
    """Code tokens without comments, docstrings or layout; numbers as ``<num>``, so
    two programs that differ only in their constants have the same tokens."""
    out: list[str] = []
    previous = tokenize.NEWLINE
    try:
        stream = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, SyntaxError):
        return code.split()
    for tok in stream:
        if tok.type in _LAYOUT:
            if tok.type in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT):
                previous = tokenize.NEWLINE
            continue
        if tok.type == tokenize.STRING and previous == tokenize.NEWLINE:
            continue  # a docstring or a bare string statement
        previous = tok.type
        if tok.type == tokenize.NUMBER:
            out.append("<num>")
        elif tok.type == tokenize.STRING:
            out.append("<str>")
        else:
            out.append(tok.string)
    return out


def _exact_tokens(code: str) -> list[str] | None:
    """Every token that can change what the program does, layout removed.

    Unlike ``tokens``, constants are kept exactly: whitespace inside a string
    literal is part of the program, not layout. Indentation is kept as a
    marker, since it changes block structure, but its width is not.
    """
    out: list[str] = []
    try:
        stream = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, SyntaxError):
        return None
    for tok in stream:
        if tok.type in (tokenize.COMMENT, tokenize.NL, tokenize.ENCODING):
            continue
        if tok.type in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT):
            out.append(tokenize.tok_name[tok.type])
        elif tok.type != tokenize.ENDMARKER:
            out.append(tok.string)
    return out


def same_program(a: str, b: str) -> bool:
    """True when two programs differ only in layout, so a run of one is a run
    of the other. Untokenizable code is the same only when identical."""
    if a == b:
        return True
    left, right = _exact_tokens(a), _exact_tokens(b)
    return left is not None and left == right
