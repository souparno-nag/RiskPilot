"""OpenRouter chat-completions adapter (Design §12.1).

The only module that talks to an LLM. One POST per attempt to
``https://openrouter.ai/api/v1/chat/completions`` with the model from config,
``temperature`` from config (0.2), and ``response_format={"type":
"json_object"}``.

**Never raises.** `LLMClient.call` returns an `LLMResponse`, or ``None`` on
terminal failure after appending one message to the caller's ``errors``
list, which the node returns as its ``errors`` update. The pipeline carries
on and the dashboard shows the numbers without commentary (§17).

**Retries.** Up to ``max_attempts`` attempts in all (config
``llm.max_retries``, 3). Retried: HTTP 429 and 5xx, timeouts, connection
errors, and a 200 whose body is an error or has no message content. Before
attempt *k+1* it waits ``backoff_base · 2^(k-1)`` seconds (1 s, 2 s), or the
server's ``Retry-After`` if longer, capped at ``MAX_BACKOFF_SECONDS``. Any
other 4xx (bad key, no credits, a request the model rejects) fails at once:
repeating it can't help. A missing model or API key fails before any
request.

**API key and model.** ``OPENROUTER_API_KEY`` from the environment, else
from the repo's ``.env``. It is sent only in the ``Authorization`` header and
never logged or put in an error message. The model is ``OPENROUTER_MODEL``
(environment, else ``.env``) when set, else ``llm.model`` from
config/thresholds.yaml, so it can be swapped without touching code or the
committed config.

**Output.** ``content`` is the message text. ``parsed`` is that text read as
a JSON object, after stripping a Markdown code fence if the model added
one, or ``None`` if it isn't one. Malformed JSON is the caller's problem
(the reviewer retries once, §17), not an adapter failure.

**Logging, from day one** (§17.1). Every call, success or failure, becomes a
`CallRecord`: stage, model, outcome, attempts, wall-clock latency across all
attempts, and prompt/completion tokens. Records go to the ``riskpilot.llm``
logger, to ``client.records``, and as JSON lines to ``log_path`` when set
(`from_config` defaults it to ``eval/llm_calls.jsonl``, gitignored).
Prompts and responses are not logged. `usage_by_stage` sums the records
per stage.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import requests
from dotenv import dotenv_values

from riskpilot.adapters.config_loader import RiskPilotConfig

__all__ = [
    "OPENROUTER_URL",
    "CallRecord",
    "LLMClient",
    "LLMResponse",
    "load_api_key",
    "load_model",
    "usage_by_stage",
]

logger = logging.getLogger("riskpilot.llm")

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
API_KEY_VAR = "OPENROUTER_API_KEY"
MODEL_VAR = "OPENROUTER_MODEL"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = REPO_ROOT / ".env"
DEFAULT_LOG_PATH = REPO_ROOT / "eval" / "llm_calls.jsonl"

REQUEST_TIMEOUT_SECONDS = 60.0  # one HTTP attempt; matches the investigator's 60 s budget
BACKOFF_BASE_SECONDS = 1.0
MAX_BACKOFF_SECONDS = 20.0
_ERROR_TEXT_LIMIT = 200


@dataclass(frozen=True)
class LLMResponse:
    content: str
    parsed: dict | None  # content as a JSON object; None if it isn't one
    model: str  # the model OpenRouter reports having used
    prompt_tokens: int | None  # None when the response carries no usage
    completion_tokens: int | None
    latency_s: float  # wall-clock across all attempts, backoff included
    attempts: int


@dataclass(frozen=True)
class CallRecord:
    stage: str  # "investigator" | "commentary" | "reviewer" | ...
    model: str | None  # requested model
    ok: bool
    attempts: int
    latency_s: float
    prompt_tokens: int | None
    completion_tokens: int | None
    error: str | None
    at: str  # ISO timestamp, UTC, when the call finished


class _Retryable(Exception):
    """A failed attempt worth repeating."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class _Terminal(Exception):
    """A failure that repeating can't fix."""


def _setting(name: str, env_file: Path | str | None) -> str | None:
    """``name`` from the environment, else from ``env_file``; blank is unset."""
    value = os.environ.get(name, "").strip()
    if not value and env_file is not None and Path(env_file).is_file():
        value = (dotenv_values(env_file).get(name) or "").strip()
    return value or None


def load_api_key(env_file: Path | str | None = DEFAULT_ENV_FILE) -> str | None:
    """``OPENROUTER_API_KEY`` from the environment, else from ``env_file``."""
    return _setting(API_KEY_VAR, env_file)


def load_model(cfg: RiskPilotConfig, env_file: Path | str | None = DEFAULT_ENV_FILE) -> str | None:
    """``OPENROUTER_MODEL`` (environment, else ``env_file``), else ``llm.model``."""
    return _setting(MODEL_VAR, env_file) or cfg.thresholds.llm.model


def usage_by_stage(records: Sequence[CallRecord]) -> dict[str, dict[str, Any]]:
    """Calls, failures, total latency and tokens per stage."""
    out: dict[str, dict[str, Any]] = {}
    for r in records:
        s = out.setdefault(
            r.stage,
            {"calls": 0, "failures": 0, "latency_s": 0.0, "prompt_tokens": 0, "completion_tokens": 0},
        )
        s["calls"] += 1
        s["failures"] += not r.ok
        s["latency_s"] += r.latency_s
        s["prompt_tokens"] += r.prompt_tokens or 0
        s["completion_tokens"] += r.completion_tokens or 0
    return out


def parse_json_object(content: str) -> dict | None:
    """``content`` as a JSON object, allowing a surrounding Markdown code fence."""
    text = content.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S | re.I)
    if fenced:
        text = fenced.group(1)
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


@dataclass
class LLMClient:
    model: str | None
    api_key: str | None = field(default=None, repr=False)
    temperature: float = 0.2
    max_attempts: int = 3
    timeout: float = REQUEST_TIMEOUT_SECONDS
    backoff_base: float = BACKOFF_BASE_SECONDS
    log_path: Path | None = None
    post: Callable[..., Any] = requests.post  # tests pass a fake: no network
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    records: list[CallRecord] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def from_config(
        cls,
        cfg: RiskPilotConfig,
        *,
        env_file: Path | str | None = DEFAULT_ENV_FILE,
        log_path: Path | None = DEFAULT_LOG_PATH,
        **kwargs,
    ) -> LLMClient:
        llm = cfg.thresholds.llm
        return cls(
            model=load_model(cfg, env_file),
            api_key=load_api_key(env_file),
            temperature=llm.temperature,
            max_attempts=llm.max_retries,
            log_path=log_path,
            **kwargs,
        )

    # ------------------------------------------------------------------

    def call(
        self,
        prompt: str | Sequence[dict],
        *,
        stage: str,
        errors: list[str] | None = None,
    ) -> LLMResponse | None:
        """One chat completion, or ``None`` with a message added to ``errors``.

        ``prompt`` is a single user message, or a list of ``{"role",
        "content"}`` messages.
        """
        start = self.clock()
        attempts = 0
        try:
            if not self.model:
                raise _Terminal(f"no model: set {MODEL_VAR} in .env or llm.model in config")
            if not self.api_key:
                raise _Terminal(f"{API_KEY_VAR} is not set (put it in .env)")
            messages = (
                [{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt)
            )
            body = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "response_format": {"type": "json_object"},
            }
            while True:
                attempts += 1
                try:
                    data = self._attempt(body)
                    break
                except _Retryable as e:
                    if attempts >= self.max_attempts:
                        raise _Terminal(str(e)) from None
                    delay = self.backoff_base * 2 ** (attempts - 1)
                    if e.retry_after is not None:
                        delay = max(delay, e.retry_after)
                    delay = min(delay, MAX_BACKOFF_SECONDS)
                    logger.info(
                        "llm stage=%s attempt %d failed (%s); retrying in %.1fs",
                        stage, attempts, e, delay,
                    )  # fmt: skip
                    self.sleep(delay)
            response = self._response(data, start, attempts)
        except _Terminal as e:
            return self._fail(stage, str(e), start, attempts, errors)
        except Exception as e:  # never let an LLM failure escape a node
            return self._fail(stage, f"unexpected {type(e).__name__}: {e}", start, attempts, errors)

        self._record(
            CallRecord(
                stage=stage,
                model=self.model,
                ok=True,
                attempts=attempts,
                latency_s=response.latency_s,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                error=None,
                at=_now(),
            )
        )
        return response

    # ------------------------------------------------------------------

    def _attempt(self, body: dict) -> dict:
        """One POST. Returns the decoded body, or raises `_Retryable`/`_Terminal`."""
        try:
            resp = self.post(
                OPENROUTER_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=body,
                timeout=self.timeout,
            )
        except requests.Timeout:
            raise _Retryable(f"no response within {self.timeout:.0f}s") from None
        except requests.ConnectionError as e:
            raise _Retryable(f"connection failed ({type(e).__name__})") from None

        status = resp.status_code
        try:
            data = resp.json()
        except ValueError:
            data = None
        if status == 429 or status >= 500:
            raise _Retryable(
                f"HTTP {status}{_error_detail(data)}", _retry_after(getattr(resp, "headers", None))
            )
        if status >= 400:
            raise _Terminal(f"HTTP {status}{_error_detail(data)}")
        if not isinstance(data, dict):
            raise _Retryable("response body is not JSON")
        if "error" in data:
            code = data["error"].get("code") if isinstance(data["error"], dict) else None
            detail = f"error in response body{_error_detail(data)}"
            if isinstance(code, int) and 400 <= code < 500 and code != 429:
                raise _Terminal(detail)
            raise _Retryable(detail)
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise _Retryable("response has no message content") from None
        if not isinstance(content, str) or not content.strip():
            raise _Retryable("response message is empty")
        return data

    def _response(self, data: dict, start: float, attempts: int) -> LLMResponse:
        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        return LLMResponse(
            content=content,
            parsed=parse_json_object(content),
            model=str(data.get("model") or self.model),
            prompt_tokens=_int_or_none(usage.get("prompt_tokens")),
            completion_tokens=_int_or_none(usage.get("completion_tokens")),
            latency_s=self.clock() - start,
            attempts=attempts,
        )

    def _fail(self, stage, reason, start, attempts, errors) -> None:
        tries = f" after {attempts} attempt{'s' if attempts != 1 else ''}" if attempts else ""
        message = f"LLM call failed at stage '{stage}'{tries}: {reason}. Continuing without it."
        self._record(
            CallRecord(
                stage=stage,
                model=self.model,
                ok=False,
                attempts=attempts,
                latency_s=self.clock() - start,
                prompt_tokens=None,
                completion_tokens=None,
                error=reason,
                at=_now(),
            )
        )
        if errors is not None:
            errors.append(message)
        return None

    def _record(self, record: CallRecord) -> None:
        logger.info(
            "llm stage=%s model=%s ok=%s attempts=%d latency=%.2fs tokens=%s/%s%s",
            record.stage, record.model, record.ok, record.attempts, record.latency_s,
            record.prompt_tokens, record.completion_tokens,
            f" error={record.error}" if record.error else "",
        )  # fmt: skip
        with self._lock:
            self.records.append(record)
            if self.log_path is None:
                return
            try:
                path = Path(self.log_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(asdict(record)) + "\n")
            except OSError as e:  # a full disk must not fail the call
                logger.warning("could not append LLM call log to %s: %s", self.log_path, e)


def _error_detail(data: Any) -> str:
    """``": <provider message>"`` from an OpenRouter error body, if there is one."""
    err = data.get("error") if isinstance(data, dict) else None
    msg = err.get("message") if isinstance(err, dict) else err if isinstance(err, str) else None
    if not msg:
        return ""
    msg = " ".join(str(msg).split())
    return ": " + (msg[:_ERROR_TEXT_LIMIT] + "…" if len(msg) > _ERROR_TEXT_LIMIT else msg)


def _retry_after(headers: Any) -> float | None:
    try:
        value = float(headers.get("Retry-After"))
    except (AttributeError, TypeError, ValueError):
        return None
    return value if value >= 0 else None


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
