"""T4.2: OpenRouter adapter (Design §12.1). HTTP is faked: no request leaves the machine.

The other providers (Groq, claude-cli) and per-use selection (T4.4) are in
`tests/test_llm_providers.py`, which shares the guard below.
"""

from __future__ import annotations

import json
import subprocess

import pytest
import requests

from riskpilot.adapters import llm as llm_mod
from riskpilot.adapters.config_loader import load_config
from riskpilot.adapters.llm import OPENROUTER_URL, LLMClient, load_api_key, load_model, usage_by_stage

KEY = "sk-or-test-not-a-real-key"
MODEL = "vendor/some-model"

# Every setting the adapter reads: none may leak in from the developer's shell.
ADAPTER_VARS = (
    llm_mod.PROVIDER_VAR, llm_mod.JUDGE_PROVIDER_VAR, llm_mod.JUDGE_MODEL_VAR, llm_mod.HOSTED_VAR,
    *(p.key_var for p in llm_mod.PROVIDERS.values() if p.key_var),
    *(p.model_var for p in llm_mod.PROVIDERS.values()),
)  # fmt: skip


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Any real HTTP request or subprocess from this module is a test bug.

    The adapter swallows every exception, so raising alone could go unseen:
    attempts are recorded and fail the test at teardown.
    """
    attempts = []

    def boom(self, method, url, *a, **k):
        attempts.append(url)
        raise AssertionError("test tried to reach the network")

    def no_subprocess(cmd, *a, **k):
        attempts.append(cmd[0] if isinstance(cmd, list) else cmd)
        raise AssertionError("test tried to run a real subprocess")

    monkeypatch.setattr(requests.Session, "request", boom)
    monkeypatch.setattr(subprocess, "run", no_subprocess)
    for var in ADAPTER_VARS:
        monkeypatch.delenv(var, raising=False)
    yield attempts
    assert attempts == [], f"real HTTP request or subprocess attempted: {attempts}"


class FakeResponse:
    def __init__(self, status=200, body=None, headers=None, text=None):
        self.status_code = status
        self._body = body
        self.headers = headers or {}
        self.text = text if text is not None else json.dumps(body)

    def json(self):
        if self._body is None:
            raise ValueError("no JSON")
        return self._body


def ok(content='{"answer": 1}', *, prompt=120, completion=30, model=MODEL):
    return FakeResponse(
        200,
        {
            "id": "gen-1",
            "model": model,
            "choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
        },
    )


def http_error(status, message="upstream trouble", headers=None):
    return FakeResponse(status, {"error": {"code": status, "message": message}}, headers)


class FakePost:
    """Plays back scripted responses (or raises scripted exceptions), recording each call."""

    def __init__(self, *script):
        self.script = list(script)
        self.calls = []

    def __call__(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeClock:
    """Each read advances 0.5 s; sleeps advance by their length."""

    def __init__(self):
        self.t = 0.0
        self.sleeps = []

    def __call__(self):
        self.t += 0.5
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def client(post, *, tmp_path=None, **kw):
    clock = FakeClock()
    c = LLMClient(
        model=kw.pop("model", MODEL),
        api_key=kw.pop("api_key", KEY),
        post=post,
        sleep=clock.sleep,
        clock=clock,
        log_path=(tmp_path / "llm_calls.jsonl") if tmp_path else None,
        **kw,
    )
    return c, clock


# --------------------------------------------------------------------------
# The request
# --------------------------------------------------------------------------


def test_posts_chat_completion_with_json_mode():
    post = FakePost(ok())
    c, _ = client(post)
    c.call("Summarize the risk.", stage="commentary")

    (req,) = post.calls
    assert req["url"] == OPENROUTER_URL == "https://openrouter.ai/api/v1/chat/completions"
    assert req["headers"]["Authorization"] == f"Bearer {KEY}"
    assert req["json"] == {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Summarize the risk."}],
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
    }
    assert req["timeout"] == llm_mod.REQUEST_TIMEOUT_SECONDS


def test_message_list_is_sent_as_is():
    post = FakePost(ok())
    c, _ = client(post)
    messages = [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "Go."}]
    c.call(messages, stage="reviewer")
    assert post.calls[0]["json"]["messages"] == messages


def test_from_config_takes_model_temperature_attempts_and_key(tmp_path):
    cfg = load_config(benchmark_probe=lambda t: True)
    env = tmp_path / ".env"
    env.write_text(f"{llm_mod.API_KEY_VAR}={KEY}\n")

    c = LLMClient.from_config(cfg, env_file=env, log_path=None)
    assert c.model == cfg.thresholds.llm.model  # null until the model is chosen
    assert c.temperature == cfg.thresholds.llm.temperature == 0.2
    assert c.max_attempts == cfg.thresholds.llm.max_retries == 3
    assert c.api_key == KEY
    assert KEY not in repr(c)


def test_model_from_env_file_overrides_config(tmp_path, monkeypatch):
    cfg = load_config(benchmark_probe=lambda t: True)
    env = tmp_path / ".env"
    env.write_text(f"{llm_mod.API_KEY_VAR}={KEY}\n{llm_mod.MODEL_VAR}=vendor/from-dotenv\n")
    assert LLMClient.from_config(cfg, env_file=env, log_path=None).model == "vendor/from-dotenv"

    monkeypatch.setenv(llm_mod.MODEL_VAR, "vendor/from-environment")
    assert load_model(cfg, env) == "vendor/from-environment"
    monkeypatch.delenv(llm_mod.MODEL_VAR)

    # Blank or absent: fall back to llm.model.
    env.write_text(f"{llm_mod.MODEL_VAR}=\n")
    assert load_model(cfg, env) == cfg.thresholds.llm.model


def test_api_key_environment_beats_env_file(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(f"{llm_mod.API_KEY_VAR}=from-file\n")
    assert load_api_key(env) == "from-file"
    monkeypatch.setenv(llm_mod.API_KEY_VAR, "from-env")
    assert load_api_key(env) == "from-env"
    monkeypatch.delenv(llm_mod.API_KEY_VAR)
    assert load_api_key(tmp_path / "missing.env") is None


# --------------------------------------------------------------------------
# The response
# --------------------------------------------------------------------------


def test_returns_content_parsed_json_model_and_usage():
    c, _ = client(FakePost(ok('{"hypothesis": "idiosyncratic"}', model="vendor/routed-model")))
    r = c.call("x", stage="investigator")
    assert r.content == '{"hypothesis": "idiosyncratic"}'
    assert r.parsed == {"hypothesis": "idiosyncratic"}
    assert r.model == "vendor/routed-model"  # what OpenRouter actually used
    assert (r.prompt_tokens, r.completion_tokens, r.attempts) == (120, 30, 1)


def test_fenced_json_is_parsed_and_non_json_is_not_a_failure():
    c, _ = client(FakePost(ok('```json\n{"a": 1}\n```'), ok("not json at all"), ok("[1, 2]")))
    errors = []
    assert c.call("x", stage="s", errors=errors).parsed == {"a": 1}
    # The call worked; whether the text is usable is the node's decision (§17).
    prose = c.call("x", stage="s", errors=errors)
    assert prose.content == "not json at all" and prose.parsed is None
    assert c.call("x", stage="s", errors=errors).parsed is None  # an array, not an object
    assert errors == []


def test_missing_usage_is_none_not_zero():
    body = ok()._body
    del body["usage"]
    c, _ = client(FakePost(FakeResponse(200, body)))
    r = c.call("x", stage="s")
    assert r.prompt_tokens is None and r.completion_tokens is None


# --------------------------------------------------------------------------
# Retries
# --------------------------------------------------------------------------


def test_backoff_on_429_and_5xx_then_success():
    post = FakePost(http_error(429), http_error(503), ok())
    c, clock = client(post)
    errors = []
    r = c.call("x", stage="commentary", errors=errors)

    assert r is not None and r.attempts == 3
    assert len(post.calls) == 3
    assert clock.sleeps == [1.0, 2.0]  # exponential
    assert errors == []


def test_retry_after_is_honoured_and_capped():
    post = FakePost(
        http_error(429, headers={"Retry-After": "7"}),
        http_error(429, headers={"Retry-After": "3600"}),
        ok(),
    )
    c, clock = client(post)
    assert c.call("x", stage="s") is not None
    assert clock.sleeps == [7.0, llm_mod.MAX_BACKOFF_SECONDS]


def test_gives_up_after_three_attempts():
    post = FakePost(http_error(500), http_error(502), http_error(503, "overloaded"))
    c, clock = client(post)
    errors = []
    assert c.call("x", stage="commentary", errors=errors) is None

    assert len(post.calls) == 3  # never a fourth
    assert clock.sleeps == [1.0, 2.0]  # no sleep after the last attempt
    (msg,) = errors
    assert "stage 'commentary'" in msg and "after 3 attempts" in msg
    assert "HTTP 503: overloaded" in msg


def test_network_errors_are_retried():
    post = FakePost(requests.ConnectionError("reset"), requests.Timeout("slow"), ok())
    c, clock = client(post)
    assert c.call("x", stage="s").attempts == 3
    assert clock.sleeps == [1.0, 2.0]


def test_empty_or_malformed_200_is_retried():
    empty = ok("   ")
    no_choices = FakeResponse(200, {"id": "gen-2", "choices": []})
    not_json = FakeResponse(200, None, text="<html>gateway</html>")
    c, _ = client(FakePost(empty, no_choices, not_json))
    errors = []
    assert c.call("x", stage="s", errors=errors) is None
    assert "response body is not JSON" in errors[0]

    c, _ = client(FakePost(no_choices, ok()))
    assert c.call("x", stage="s").attempts == 2


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404])
def test_other_4xx_fails_fast(status):
    post = FakePost(http_error(status, "nope"))
    c, clock = client(post)
    errors = []
    assert c.call("x", stage="reviewer", errors=errors) is None
    assert len(post.calls) == 1 and clock.sleeps == []
    assert f"HTTP {status}: nope" in errors[0]
    assert KEY not in errors[0]


def test_error_in_200_body_follows_its_code():
    # OpenRouter can report a provider failure inside a 200.
    c, _ = client(FakePost(FakeResponse(200, {"error": {"code": 502, "message": "provider down"}}), ok()))
    assert c.call("x", stage="s").attempts == 2
    c, _ = client(FakePost(FakeResponse(200, {"error": {"code": 400, "message": "bad schema"}})))
    errors = []
    assert c.call("x", stage="s", errors=errors) is None
    assert "bad schema" in errors[0] and "after 1 attempt:" in errors[0]


# --------------------------------------------------------------------------
# Never raise
# --------------------------------------------------------------------------


def test_missing_model_or_key_fails_before_any_request():
    for kw, needle in [({"model": None}, "no model"), ({"api_key": None}, "OPENROUTER_API_KEY")]:
        post = FakePost()
        c, _ = client(post, **kw)
        errors = []
        assert c.call("x", stage="commentary", errors=errors) is None
        assert post.calls == []
        assert needle in errors[0]


@pytest.mark.parametrize(
    "script",
    [
        [ValueError("transport bug")],
        [RuntimeError("boom")],
        [object()],  # not a response at all
        [FakeResponse(200, {"choices": [{"message": {"content": 42}}]})] * 3,
    ],
)
def test_no_exception_escapes(script):
    c, _ = client(FakePost(*script))
    errors = []
    assert c.call("x", stage="investigator", errors=errors) is None
    assert len(errors) == 1 and "stage 'investigator'" in errors[0]


def test_errors_list_is_optional():
    c, _ = client(FakePost(http_error(401)))
    assert c.call("x", stage="s") is None
    assert c.records[-1].ok is False


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------


def test_every_call_logs_stage_latency_and_tokens(tmp_path, caplog):
    post = FakePost(ok(prompt=100, completion=20), http_error(429), ok(prompt=50, completion=5), http_error(401))
    c, _ = client(post, tmp_path=tmp_path)
    with caplog.at_level("INFO", logger="riskpilot.llm"):
        c.call("SECRET PROMPT", stage="commentary")
        c.call("SECRET PROMPT", stage="investigator")
        c.call("SECRET PROMPT", stage="investigator")

    assert [(r.stage, r.ok, r.attempts) for r in c.records] == [
        ("commentary", True, 1),
        ("investigator", True, 2),
        ("investigator", False, 1),
    ]
    # Fake clock: 0.5 s per read; the retry adds a 1 s backoff.
    assert [r.latency_s for r in c.records] == [0.5, 1.5, 0.5]
    assert c.records[1].prompt_tokens == 50

    lines = [json.loads(x) for x in (tmp_path / "llm_calls.jsonl").read_text().splitlines()]
    assert [x["stage"] for x in lines] == ["commentary", "investigator", "investigator"]
    assert lines[0]["completion_tokens"] == 20 and lines[0]["model"] == MODEL
    assert "HTTP 401" in lines[2]["error"]
    log_text = (tmp_path / "llm_calls.jsonl").read_text() + caplog.text
    assert "SECRET PROMPT" not in log_text and KEY not in log_text
    assert "stage=commentary" in caplog.text and "tokens=100/20" in caplog.text

    assert usage_by_stage(c.records) == {
        "commentary": {"calls": 1, "failures": 0, "latency_s": 0.5, "prompt_tokens": 100, "completion_tokens": 20},
        "investigator": {"calls": 2, "failures": 1, "latency_s": 2.0, "prompt_tokens": 50, "completion_tokens": 5},
    }


def test_unwritable_log_does_not_fail_the_call(tmp_path):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("")
    c, _ = client(FakePost(ok()))
    c.log_path = blocker / "llm_calls.jsonl"
    assert c.call("x", stage="s") is not None
    assert len(c.records) == 1


def test_network_guard_catches_the_default_transport(no_network):
    """The guard above really intercepts `requests.post`, the default transport."""
    c = LLMClient(model=MODEL, api_key=KEY, sleep=lambda s: None, max_attempts=1)
    errors = []
    assert c.call("x", stage="s", errors=errors) is None
    assert no_network == [OPENROUTER_URL]
    no_network.clear()  # expected here; any other test reaching it fails
