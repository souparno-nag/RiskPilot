"""LLM adapter: one client, three providers, chosen per use (Design §12.1).

The only module that talks to an LLM.

**Providers.**

- ``openrouter``: POST to ``https://openrouter.ai/api/v1/chat/completions``.
- ``groq``: POST to ``https://api.groq.com/openai/v1/chat/completions``. Same
  OpenAI-style body and response as OpenRouter.
- ``claude-cli``: runs the user's own Claude Code CLI (``claude -p``) on their
  Claude subscription login. For local testing and the eval only, **never a
  hosted deployment** (see "Hosted rule" below).

The HTTP providers send the model, the messages, ``temperature`` from config
(0.2) and ``response_format={"type": "json_object"}``. The CLI has no
temperature or JSON-mode flag: its system prompt asks for one JSON object, and
``parsed`` is checked the same way.

**Which provider, per use** (from the environment, else the repo's ``.env``):

- role ``"pipeline"`` (investigator, writer, reviewer): ``LLM_PROVIDER``,
  default ``openrouter``. The model is the provider's own variable
  (``OPENROUTER_MODEL``, ``GROQ_MODEL``, ``CLAUDE_CLI_MODEL``), else
  ``llm.model`` from config/thresholds.yaml.
- role ``"judge"`` (the T7.2 eval judge): ``JUDGE_PROVIDER`` and
  ``JUDGE_MODEL``, with no fallback to the pipeline's settings, so the judge is
  always a deliberate, separate choice.

Keys are ``OPENROUTER_API_KEY`` and ``GROQ_API_KEY``. A key is sent only in
the ``Authorization`` header and never logged or put in an error message.
``claude-cli`` needs no key; a blank ``CLAUDE_CLI_MODEL`` means the CLI's
default model.

**claude-cli, per call.** ``claude -p --output-format json`` with built-in
tools off (``--tools ""``), no MCP servers (``--strict-mcp-config``), no skills
(``--disable-slash-commands``), no user customizations such as CLAUDE.md,
hooks or plugins (``--safe-mode``), no saved transcript
(``--no-session-persistence``), and a short JSON-only ``--system-prompt`` in
place of the coding-agent one. The prompt goes on stdin, never in argv. Each
call runs in a fresh empty temporary directory, removed afterwards, so no
project instructions load. The child's environment drops every
``ANTHROPIC_*`` variable, so the call can only use the subscription login and
never bills an API key. It also drops the provider keys and the
``CLAUDE_CODE_*`` session variables of any Claude Code session it was started
from, keeping ``CLAUDE_CODE_OAUTH_TOKEN``.

**Hosted rule.** With ``RISKPILOT_HOSTED`` set (``1``/``true``/``yes``),
``claude-cli`` is refused for every role. A deployment other people can reach
must set it and must use ``openrouter`` or ``groq``.

**Never raises.** `LLMClient.call` returns an `LLMResponse`, or ``None`` on
terminal failure after appending one message to the caller's ``errors``
list, which the node returns as its ``errors`` update. The pipeline carries
on and the dashboard shows the numbers without commentary (§17). A
configuration problem (unknown provider, missing key or model, claude-cli
when hosted) fails before any request; `LLMClient.problem` names it.

**Retries.** Up to ``max_attempts`` attempts in all (config
``llm.max_retries``, 3). Before attempt *k+1* it waits ``backoff_base ·
2^(k-1)`` seconds (1 s, 2 s), or the server's ``Retry-After`` if longer,
capped at ``MAX_BACKOFF_SECONDS``.

- HTTP: retried on 429 and 5xx, timeouts, connection errors, and a 200 whose
  body is an error or has no message content. Any other 4xx (bad key, no
  credits, a request the model rejects) fails at once.
- claude-cli: retried on a timeout, output that isn't the JSON result, an
  empty result, and an error that reads as transient (overloaded, 5xx, rate
  limit, connection). Fails at once when the CLI is missing or exits with no
  JSON result, and on any other reported error, including the subscription's
  usage limit and a missing login: repeating them only spends usage.

**Output.** ``content`` is the reply text. ``parsed`` is that text read as a
JSON object, after stripping a Markdown code fence if the model added one, or
``None`` if it isn't one. Malformed JSON is the caller's problem (the
reviewer retries once, §17), not an adapter failure. ``model`` is what the
provider reports using (for claude-cli, the model in its ``modelUsage``).

**Logging, from day one** (§17.1). Every call, success or failure, becomes a
`CallRecord`: stage, provider, model, outcome, attempts, wall-clock latency
across all attempts, and prompt/completion tokens. Records go to the
``riskpilot.llm`` logger, to ``client.records``, and as JSON lines to
``log_path`` when set (`from_config` defaults it to ``eval/llm_calls.jsonl``,
gitignored). Prompts and responses are not logged. `usage_by_stage` sums the
records per stage.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import requests
from dotenv import dotenv_values

from riskpilot.adapters.config_loader import RiskPilotConfig

__all__ = [
    "GROQ_URL",
    "OPENROUTER_URL",
    "PROVIDERS",
    "CallRecord",
    "LLMClient",
    "LLMResponse",
    "Provider",
    "is_hosted",
    "load_api_key",
    "load_model",
    "usage_by_stage",
]

logger = logging.getLogger("riskpilot.llm")

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
API_KEY_VAR = "OPENROUTER_API_KEY"
MODEL_VAR = "OPENROUTER_MODEL"
PROVIDER_VAR = "LLM_PROVIDER"
JUDGE_PROVIDER_VAR = "JUDGE_PROVIDER"
JUDGE_MODEL_VAR = "JUDGE_MODEL"
HOSTED_VAR = "RISKPILOT_HOSTED"
DEFAULT_PROVIDER = "openrouter"
ROLES = ("pipeline", "judge")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = REPO_ROOT / ".env"
DEFAULT_LOG_PATH = REPO_ROOT / "eval" / "llm_calls.jsonl"

REQUEST_TIMEOUT_SECONDS = 60.0  # one HTTP attempt; matches the investigator's 60 s budget
# One claude-cli attempt, wall clock (an HTTP timeout is between bytes). A
# backstop only: the investigator's own deadline still applies (§12.0).
CLI_TIMEOUT_SECONDS = 300.0
BACKOFF_BASE_SECONDS = 1.0
MAX_BACKOFF_SECONDS = 20.0
_ERROR_TEXT_LIMIT = 200

CLAUDE_BIN = "claude"
CLI_SYSTEM_PROMPT = (
    "You answer requests from a program that parses your reply as JSON. "
    "Do what the user message asks and reply with exactly one JSON object: "
    "no text before or after it and no Markdown code fence."
)
# Kept from the CLAUDE_CODE_* prefix the child otherwise loses: the
# subscription token from `claude setup-token`, for machines without a login.
_CLI_ENV_KEEP = frozenset({"CLAUDE_CODE_OAUTH_TOKEN"})
_CLI_ENV_DROP = frozenset({"CLAUDECODE", "CLAUDE_PID", "CLAUDE_EFFORT"})
_CLI_TERMINAL = re.compile(
    r"usage limit|limit reached|/login|log ?in|logged|auth|api key|credit|billing|permission|invalid",
    re.I,
)
_CLI_RETRYABLE = re.compile(
    r"overloaded|\b5\d\d\b|rate.?limit|\b429\b|timed? ?out|timeout|connection|network|econn|socket",
    re.I,
)


@dataclass(frozen=True)
class Provider:
    name: str
    url: str | None  # None: the claude CLI, not HTTP
    key_var: str | None  # None: no key (claude-cli uses the CLI's own login)
    model_var: str


PROVIDERS: dict[str, Provider] = {
    "openrouter": Provider("openrouter", OPENROUTER_URL, API_KEY_VAR, MODEL_VAR),
    "groq": Provider("groq", GROQ_URL, "GROQ_API_KEY", "GROQ_MODEL"),
    "claude-cli": Provider("claude-cli", None, None, "CLAUDE_CLI_MODEL"),
}


@dataclass(frozen=True)
class LLMResponse:
    content: str
    parsed: dict | None  # content as a JSON object; None if it isn't one
    model: str  # the model the provider reports having used
    prompt_tokens: int | None  # None when the response carries no usage
    completion_tokens: int | None
    latency_s: float  # wall-clock across all attempts, backoff included
    attempts: int


@dataclass(frozen=True)
class CallRecord:
    stage: str  # "investigator" | "commentary" | "reviewer" | "judge" | ...
    model: str | None  # requested model
    ok: bool
    attempts: int
    latency_s: float
    prompt_tokens: int | None
    completion_tokens: int | None
    error: str | None
    at: str  # ISO timestamp, UTC, when the call finished
    provider: str = DEFAULT_PROVIDER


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


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def is_hosted(env_file: Path | str | None = DEFAULT_ENV_FILE) -> bool:
    """``RISKPILOT_HOSTED`` is set (environment, else ``.env``): a deployment
    other people reach. The client then refuses claude-cli; the dashboard
    makes no LLM call at all (§13)."""
    return _truthy(_setting(HOSTED_VAR, env_file))


def load_provider(role: str = "pipeline", env_file: Path | str | None = DEFAULT_ENV_FILE) -> str | None:
    """The provider name for ``role``: ``LLM_PROVIDER`` (default openrouter) or ``JUDGE_PROVIDER``."""
    if role == "judge":
        value = _setting(JUDGE_PROVIDER_VAR, env_file)
    else:
        value = _setting(PROVIDER_VAR, env_file) or DEFAULT_PROVIDER
    return value.lower() if value else None


def load_api_key(
    env_file: Path | str | None = DEFAULT_ENV_FILE, provider: str = DEFAULT_PROVIDER
) -> str | None:
    """The provider's API key from the environment, else from ``env_file``."""
    spec = PROVIDERS.get(provider)
    return _setting(spec.key_var, env_file) if spec and spec.key_var else None


def load_model(
    cfg: RiskPilotConfig,
    env_file: Path | str | None = DEFAULT_ENV_FILE,
    provider: str = DEFAULT_PROVIDER,
    role: str = "pipeline",
) -> str | None:
    """Judge: ``JUDGE_MODEL`` only. Pipeline: the provider's model variable, else ``llm.model``."""
    if role == "judge":
        return _setting(JUDGE_MODEL_VAR, env_file)
    spec = PROVIDERS.get(provider)
    return (_setting(spec.model_var, env_file) if spec else None) or cfg.thresholds.llm.model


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


def cli_environment(environ: Mapping[str, str]) -> dict[str, str]:
    """The claude-cli child's environment: no API keys, no parent-session variables."""
    secrets = {p.key_var for p in PROVIDERS.values() if p.key_var}
    return {
        k: v
        for k, v in environ.items()
        if not k.startswith("ANTHROPIC_")
        and k not in secrets
        and k not in _CLI_ENV_DROP
        and (not k.startswith("CLAUDE_CODE_") or k in _CLI_ENV_KEEP)
    }


def _run_subprocess(*args, **kwargs):
    # Looked up at call time, so tests can patch `subprocess.run` (the guard).
    return subprocess.run(*args, **kwargs)


@dataclass
class LLMClient:
    model: str | None
    api_key: str | None = field(default=None, repr=False)
    provider: str = DEFAULT_PROVIDER
    temperature: float = 0.2
    max_attempts: int = 3
    timeout: float | None = None  # per attempt; None: the provider's default
    backoff_base: float = BACKOFF_BASE_SECONDS
    log_path: Path | None = None
    hosted: bool = False  # True refuses claude-cli (RISKPILOT_HOSTED)
    role: str = "pipeline"
    # Extra request-body fields for HTTP providers, e.g. the eval judge's
    # {"reasoning_effort": "low", "max_completion_tokens": 1200} on Groq.
    # claude-cli ignores them.
    extra_body: dict = field(default_factory=dict)
    post: Callable[..., Any] = requests.post  # tests pass a fake: no network
    run: Callable[..., Any] = _run_subprocess  # claude-cli; tests pass a fake
    claude_bin: str = CLAUDE_BIN
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    records: list[CallRecord] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def from_config(
        cls,
        cfg: RiskPilotConfig,
        *,
        role: str = "pipeline",
        env_file: Path | str | None = DEFAULT_ENV_FILE,
        log_path: Path | None = DEFAULT_LOG_PATH,
        **kwargs,
    ) -> LLMClient:
        """The client for ``role`` ("pipeline" or "judge") as ``.env`` configures it.

        Never raises: a configuration problem shows in `problem` and fails
        every call before any request.
        """
        llm = cfg.thresholds.llm
        provider = load_provider(role, env_file) or ""
        return cls(
            model=load_model(cfg, env_file, provider, role),
            api_key=load_api_key(env_file, provider),
            provider=provider,
            temperature=llm.temperature,
            max_attempts=llm.max_retries,
            log_path=log_path,
            hosted=_truthy(_setting(HOSTED_VAR, env_file)),
            role=role,
            **kwargs,
        )

    @property
    def problem(self) -> str | None:
        """Why a call can't be made, or ``None`` when the configuration is complete."""
        if self.role not in ROLES:
            return f"unknown LLM role {self.role!r} (expected one of {', '.join(ROLES)})"
        var = JUDGE_PROVIDER_VAR if self.role == "judge" else PROVIDER_VAR
        if not self.provider:
            return f"no provider: set {var} in .env ({', '.join(PROVIDERS)})"
        spec = PROVIDERS.get(self.provider)
        if spec is None:
            return f"unknown provider {self.provider!r} in {var} (expected one of {', '.join(PROVIDERS)})"
        if spec.url is None and self.hosted:
            return (
                f"provider claude-cli is refused when {HOSTED_VAR} is set: a hosted deployment "
                "must never use the Claude login; use openrouter or groq"
            )
        if spec.url is not None and not self.model:
            where = JUDGE_MODEL_VAR if self.role == "judge" else f"{spec.model_var} in .env or llm.model in config"
            return f"no model: set {where}"
        if spec.key_var and not self.api_key:
            return f"{spec.key_var} is not set (put it in .env)"
        return None

    def describe(self) -> str:
        """``provider/model`` for printing; never includes the key."""
        model = self.model or ("CLI default" if self.provider == "claude-cli" else "no model")
        return f"{self.provider or 'no provider'} ({model})"

    # ------------------------------------------------------------------

    def call(
        self,
        prompt: str | Sequence[dict],
        *,
        stage: str,
        errors: list[str] | None = None,
    ) -> LLMResponse | None:
        """One completion, or ``None`` with a message added to ``errors``.

        ``prompt`` is a single user message, or a list of ``{"role",
        "content"}`` messages.
        """
        start = self.clock()
        attempts = 0
        try:
            if self.problem:
                raise _Terminal(self.problem)
            messages = (
                [{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt)
            )
            spec = PROVIDERS[self.provider]
            attempt = self._http_attempt(spec, messages) if spec.url else self._cli_attempt(messages)
            while True:
                attempts += 1
                try:
                    content, data = attempt()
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
            response = self._response(content, data, start, attempts)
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
                provider=self.provider,
            )
        )
        return response

    # ------------------------------------------------------------------
    # HTTP providers (OpenRouter, Groq): OpenAI-style chat completions

    def _http_attempt(self, spec: Provider, messages: list[dict]) -> Callable[[], tuple[str, dict]]:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
            **self.extra_body,
        }
        timeout = self.timeout if self.timeout is not None else REQUEST_TIMEOUT_SECONDS

        def attempt() -> tuple[str, dict]:
            data = self._post(spec.url, body, timeout)
            content = data["choices"][0]["message"]["content"]
            usage = data.get("usage") or {}
            return content, {
                "model": data.get("model"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
            }

        return attempt

    def _post(self, url: str, body: dict, timeout: float) -> dict:
        """One POST. Returns the decoded body, or raises `_Retryable`/`_Terminal`."""
        try:
            resp = self.post(
                url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=body,
                timeout=timeout,
            )
        except requests.Timeout:
            raise _Retryable(f"no response within {timeout:.0f}s") from None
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

    # ------------------------------------------------------------------
    # claude-cli: the user's Claude Code CLI on their subscription login

    def cli_command(self, system_prompt: str) -> list[str]:
        """The argv for one call. The prompt is not in it: it goes on stdin."""
        cmd = [
            self.claude_bin,
            "-p",
            "--output-format", "json",
            "--tools", "",  # no built-in tools
            "--strict-mcp-config",  # no MCP servers (none given)
            "--disable-slash-commands",  # no skills
            "--safe-mode",  # no CLAUDE.md, hooks, plugins or other customizations
            "--no-session-persistence",
            "--system-prompt", system_prompt,
        ]  # fmt: skip
        if self.model:
            cmd += ["--model", self.model]
        return cmd

    def _cli_attempt(self, messages: list[dict]) -> Callable[[], tuple[str, dict]]:
        # A system message joins the system prompt; the rest is flattened into
        # one user turn (every caller sends a single user message today).
        system = "\n\n".join(
            [CLI_SYSTEM_PROMPT] + [str(m["content"]) for m in messages if m.get("role") == "system"]
        )
        text = "\n\n".join(str(m["content"]) for m in messages if m.get("role") != "system")
        cmd = self.cli_command(system)
        timeout = self.timeout if self.timeout is not None else CLI_TIMEOUT_SECONDS

        def attempt() -> tuple[str, dict]:
            with tempfile.TemporaryDirectory(prefix="riskpilot-claude-") as workdir:
                try:
                    proc = self.run(
                        cmd,
                        input=text,
                        capture_output=True,
                        text=True,
                        timeout=timeout,
                        cwd=workdir,
                        env=cli_environment(os.environ),
                    )
                except subprocess.TimeoutExpired:
                    raise _Retryable(f"claude gave no result within {timeout:.0f}s") from None
                except FileNotFoundError:
                    raise _Terminal(f"the {self.claude_bin!r} CLI is not on PATH") from None
            return self._cli_result(proc)

        return attempt

    def _cli_result(self, proc: Any) -> tuple[str, dict]:
        """The result text and usage from ``claude -p --output-format json``."""
        try:
            data = json.loads(proc.stdout or "")
        except ValueError:
            data = None
        if not isinstance(data, dict):
            if proc.returncode != 0:
                raise _Terminal(f"claude exited {proc.returncode}{_clip(proc.stderr or proc.stdout)}")
            raise _Retryable("claude output is not JSON")
        if data.get("is_error") or data.get("subtype") not in (None, "success"):
            msg = str(data.get("result") or data.get("subtype") or "unknown error")
            detail = f"claude reported an error{_clip(msg)}"
            if _CLI_TERMINAL.search(msg) or not _CLI_RETRYABLE.search(msg):
                raise _Terminal(detail)
            raise _Retryable(detail)
        result = data.get("result")
        if not isinstance(result, str) or not result.strip():
            raise _Retryable("claude returned an empty result")
        usage = data.get("usage") or {}
        prompt_parts = [
            usage.get(k)
            for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        ]
        prompt_parts = [v for v in map(_int_or_none, prompt_parts) if v is not None]
        return result, {
            "model": _cli_model(data.get("modelUsage")),
            "prompt_tokens": sum(prompt_parts) if prompt_parts else None,
            "completion_tokens": usage.get("output_tokens"),
        }

    # ------------------------------------------------------------------

    def _response(self, content: str, data: dict, start: float, attempts: int) -> LLMResponse:
        return LLMResponse(
            content=content,
            parsed=parse_json_object(content),
            model=str(data.get("model") or self.model or self.provider),
            prompt_tokens=_int_or_none(data.get("prompt_tokens")),
            completion_tokens=_int_or_none(data.get("completion_tokens")),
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
                provider=self.provider,
            )
        )
        if errors is not None:
            errors.append(message)
        return None

    def _record(self, record: CallRecord) -> None:
        logger.info(
            "llm stage=%s provider=%s model=%s ok=%s attempts=%d latency=%.2fs tokens=%s/%s%s",
            record.stage, record.provider, record.model, record.ok, record.attempts, record.latency_s,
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


def _clip(text: Any) -> str:
    """``": <text>"`` on one line, cut to the error-text limit; ``""`` if empty."""
    msg = " ".join(str(text or "").split())
    if not msg:
        return ""
    return ": " + (msg[:_ERROR_TEXT_LIMIT] + "…" if len(msg) > _ERROR_TEXT_LIMIT else msg)


def _error_detail(data: Any) -> str:
    """``": <provider message>"`` from an OpenAI-style error body, if there is one."""
    err = data.get("error") if isinstance(data, dict) else None
    msg = err.get("message") if isinstance(err, dict) else err if isinstance(err, str) else None
    return _clip(msg)


def _cli_model(model_usage: Any) -> str | None:
    """The model that wrote the reply: the ``modelUsage`` entry with most output tokens."""
    if not isinstance(model_usage, dict) or not model_usage:
        return None

    def output(item):
        usage = item[1] if isinstance(item[1], dict) else {}
        return _int_or_none(usage.get("outputTokens")) or 0

    return str(max(model_usage.items(), key=output)[0])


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
