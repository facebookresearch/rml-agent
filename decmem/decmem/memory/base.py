# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Memory interface (the Write and Retrieve operators of paper Section 3).

A memory does exactly three things in the R&D loop:

  context(task, candidates) -> str     what it injects into the Researcher prompt
  write(episode)            -> [str]   how it consumes a finished episode
  allows(intervention, sc)  -> bool    whether it still permits proposing this

`allows` is the predicate the agent loop filters candidate interventions with.
"""

from __future__ import annotations

from typing import Protocol, Sequence

from ..types import Episode, Scope


class MemorySystem(Protocol):
    name: str

    def context(self, task: str, candidates: Sequence[str]) -> str: ...

    def write(self, ep: Episode) -> list[str]: ...

    def allows(self, intervention: str, scope: Scope) -> bool: ...

    def stats(self) -> dict: ...


class BaseMemory:
    """Default no-op behaviours so subclasses only override what they change."""

    name = "base"

    def __init__(self, **kwargs) -> None:  # noqa: ANN003
        self.notes: list[str] = []
        self.n_writes = 0

    def context(self, task: str, candidates: Sequence[str]) -> str:
        return "\n".join(self.notes[-12:]) if self.notes else "(memory empty)"

    def write(self, ep: Episode) -> list[str]:
        self.n_writes += 1
        return []

    def allows(self, intervention: str, scope: Scope) -> bool:
        return True

    def stats(self) -> dict:
        return {"n_notes": len(self.notes), "n_writes": self.n_writes}
