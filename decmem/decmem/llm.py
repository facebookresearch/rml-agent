# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Client for an Ollama-compatible `/api/generate` endpoint, with JSON-mode
helpers, on-disk caching and an offline stub.

Every agent role talks to the endpoint through `OllamaLLM`. Caching is keyed on
(model, prompt, temperature, seed, format, num_ctx) so re-running an experiment
with the same seed is cheap and deterministic.

If the endpoint is unreachable, the client raises unless `allow_offline=True`,
in which case it falls back to a deterministic stub. The stub exists so the
whole pipeline can be smoke-tested without a model server -- it is NOT a valid
experimental condition. Its responses carry `stub=True`, and
`scripts/run_controlled.py --offline` tags every summary `offline: true`.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import requests

# A hosted endpoint may enforce a concurrency or rate cap and answer HTTP 429
# when it is exceeded. Every outbound call therefore goes through a
# process-wide semaphore, independent of the thread-pool size, and a 429 sets
# one shared back-off deadline that parks every worker, so that workers do not
# back off privately, re-converge and exhaust their retries together.
MAX_INFLIGHT = int(os.environ.get("OLLAMA_MAX_INFLIGHT", "2"))
MAX_RETRIES = int(os.environ.get("OLLAMA_MAX_RETRIES", "14"))
_INFLIGHT = threading.Semaphore(MAX_INFLIGHT)

_COOLDOWN_UNTIL = 0.0
_COOLDOWN_LOCK = threading.Lock()


def _cooldown_remaining() -> float:
    with _COOLDOWN_LOCK:
        return max(0.0, _COOLDOWN_UNTIL - time.monotonic())


def _enter_cooldown(seconds: float) -> None:
    global _COOLDOWN_UNTIL
    with _COOLDOWN_LOCK:
        _COOLDOWN_UNTIL = max(_COOLDOWN_UNTIL, time.monotonic() + seconds)


def _await_cooldown() -> None:
    while True:
        remaining = _cooldown_remaining()
        if remaining <= 0:
            return
        time.sleep(min(5.0, remaining))


DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
# Sent as a bearer token when set; a local server ignores it.
DEFAULT_API_KEY = os.environ.get("OLLAMA_API_KEY", "")


@dataclass
class LLMResponse:
    text: str
    tokens: int
    stub: bool = False


class OllamaLLM:
    def __init__(
        self,
        model: str,
        host: str = DEFAULT_HOST,
        temperature: float = 0.7,
        cache_dir: str | Path = ".cache/llm",
        seed: int = 0,
        timeout: int = 180,
        allow_offline: bool = False,
        num_ctx: int = 8192,
        api_key: str = DEFAULT_API_KEY,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.api_key = api_key
        self.temperature = temperature
        self.seed = seed
        self.timeout = timeout
        self.allow_offline = allow_offline
        self.num_ctx = num_ctx
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.n_calls = 0
        self.n_tokens = 0
        self._offline = False

    # ---- plumbing --------------------------------------------------------
    def _cache_key(self, prompt: str, fmt: Optional[str]) -> Path:
        h = hashlib.sha256(
            json.dumps(
                [self.model, prompt, self.temperature, self.seed, fmt, self.num_ctx],
                sort_keys=True,
            ).encode()
        ).hexdigest()[:32]
        return self.cache_dir / f"{h}.json"

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def generate(
        self,
        prompt: str,
        system: str = "",
        fmt: Optional[str] = None,
        max_retries: int = MAX_RETRIES,
    ) -> LLMResponse:
        full = (system + "\n\n" + prompt) if system else prompt
        cache_path = self._cache_key(full, fmt)
        if cache_path.exists():
            d = json.loads(cache_path.read_text())
            self.n_calls += 1
            self.n_tokens += d.get("tokens", 0)
            return LLMResponse(d["text"], d.get("tokens", 0), d.get("stub", False))

        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "seed": self.seed,
                "num_ctx": self.num_ctx,
            },
        }
        if system:
            payload["system"] = system
        if fmt == "json":
            payload["format"] = "json"

        last_err: Optional[Exception] = None
        for attempt in range(max_retries):
            try:
                _await_cooldown()
                with _INFLIGHT:
                    r = requests.post(
                        f"{self.host}/api/generate",
                        json=payload,
                        headers=self._headers(),
                        timeout=self.timeout,
                    )
                if r.status_code == 429:
                    # Park every worker, not just this one; at most 600 s.
                    wait = min(600, 10 * (2**attempt))
                    _enter_cooldown(wait)
                    last_err = RuntimeError("HTTP 429 too many concurrent requests")
                    continue
                if r.status_code in (401, 403):
                    raise RuntimeError(
                        f"Ollama rejected the credentials (HTTP {r.status_code}). "
                        "Set OLLAMA_API_KEY, or put `api_key:` under `llm:` in "
                        "the config."
                    )
                if r.status_code == 404:
                    raise RuntimeError(
                        f"Model {self.model!r} not found at {self.host}. "
                        f"`GET {self.host}/api/tags` lists the models this "
                        "endpoint serves."
                    )
                r.raise_for_status()
                data = r.json()
                text = data.get("response", "")
                tokens = int(data.get("eval_count", 0)) + int(
                    data.get("prompt_eval_count", 0)
                )
                cache_path.write_text(json.dumps({"text": text, "tokens": tokens}))
                self.n_calls += 1
                self.n_tokens += tokens
                return LLMResponse(text, tokens)
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(1.5 * (attempt + 1))

        if self.allow_offline:
            self._offline = True
            text = _stub_response(full, self.seed)
            self.n_calls += 1
            return LLMResponse(text, 0, stub=True)

        is_remote = "localhost" not in self.host and "127.0.0.1" not in self.host
        hint = (
            "Check the host, the API key and the model name "
            f"(`GET {self.host}/api/tags` lists the served models)."
            if is_remote
            else "Start it with `ollama serve` and pull the model with "
            f"`ollama pull {self.model}`."
        )
        raise RuntimeError(
            f"Ollama call failed after {max_retries} attempts against {self.host} "
            f"(model={self.model}). {hint} Original error: {last_err}"
        )

    def generate_json(
        self, prompt: str, system: str = "", default: Optional[dict] = None
    ) -> dict[str, Any]:
        """Generate and parse a JSON object, tolerating fenced / prefixed output."""
        resp = self.generate(prompt, system=system, fmt="json")
        parsed = _extract_json(resp.text)
        if parsed is None:
            # one repair attempt
            repair = (
                "Your previous output was not valid JSON. Output ONLY a single JSON "
                "object, no prose, no code fences.\n\nPrevious output:\n"
                + resp.text[:2000]
            )
            resp2 = self.generate(repair, system=system, fmt="json")
            parsed = _extract_json(resp2.text)
        if parsed is None:
            return dict(default or {})
        return parsed


def _extract_json(text: str) -> Optional[dict]:
    text = text.strip()
    if not text:
        return None
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:  # noqa: BLE001
        pass
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[start : i + 1])
                    return obj if isinstance(obj, dict) else None
                except Exception:  # noqa: BLE001
                    return None
    return None


def _stub_response(prompt: str, seed: int) -> str:
    """Deterministic offline stand-in. Smoke-testing only -- never an experiment."""
    rng = random.Random(hashlib.sha256((prompt + str(seed)).encode()).hexdigest())
    m = re.search(r"CANDIDATES:\s*(\[[^\]]*\])", prompt)
    if m:
        try:
            cands = json.loads(m.group(1))
            if cands:
                return json.dumps(
                    {
                        "intervention": rng.choice(cands),
                        "rationale": "stub",
                        "budget": "md",
                    }
                )
        except Exception:  # noqa: BLE001
            pass
    return json.dumps({"text": "stub"})


def build_llm(model: str, cfg: dict[str, Any], seed: int = 0) -> OllamaLLM:
    return OllamaLLM(
        model=model,
        host=(cfg.get("host") or DEFAULT_HOST),
        temperature=float(cfg.get("temperature", 0.7)),
        cache_dir=cfg.get("cache_dir", ".cache/llm"),
        seed=seed,
        timeout=int(cfg.get("timeout", 180)),
        allow_offline=bool(cfg.get("allow_offline", False)),
        num_ctx=int(cfg.get("num_ctx", 8192)),
        api_key=str(cfg.get("api_key", "") or DEFAULT_API_KEY),
    )
