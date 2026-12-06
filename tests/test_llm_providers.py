"""T4.4: LLM provider per use (Design §12.1).

Groq over HTTP, the claude CLI as a subprocess, and which provider each use
gets from `.env`. HTTP and the subprocess are faked: `no_network` (shared
with `test_llm.py`) fails any test that reaches the network or runs a real
process.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from riskpilot.adapters import llm as llm_mod
from riskpilot.adapters.config_loader import load_config
from riskpilot.adapters.llm import GROQ_URL, OPENROUTER_URL, LLMClient
from test_llm import KEY, FakeClock, FakePost, http_error, no_network, ok  # noqa: F401  (fixture)

REPO = Path(__file__).resolve().parents[1]
CLI_MODEL = "claude-sonnet-5-5"


@pytest.fixture
def cfg():
    return load_config(benchmark_probe=lambda t: True)


def env_file(tmp_path, **settings) -> Path:
    path = tmp_path / ".env"
    path.write_text("".join(f"{k}={v}\n" for k, v in settings.items()))
    return path


def cli_ok(result='{"ok": true}', *, model=CLI_MODEL, side_model="claude-haiku-5-5"):
    """What `claude -p --output-format json` prints on success."""
    return {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": result,
        "num_turns": 1,
        "session_id": "00000000-0000-0000-0000-000000000000",
        "usage": {
            "input_tokens": 3,
            "cache_creation_input_tokens": 100,
            "cache_read_input_tokens": 20,
            "output_tokens": 15,
        },
        "modelUsage": {side_model: {"outputTokens": 2}, model: {"outputTokens": 15}},
    }


def cli_error(message, *, subtype="success"):
    return {"type": "result", "subtype": subtype, "is_error": True, "result": message}


def proc(body=None, *, returncode=0, stdout=None, stderr=""):
    out = stdout if stdout is not None else json.dumps(body)
    return subprocess.CompletedProcess(["claude"], returncode, out, stderr)


class FakeRun:
    """Plays back scripted processes (or exceptions), recording each call and its working dir."""

    def __init__(self, *script):
        self.script = list(script)
        self.calls = []

    def __call__(self, cmd, **kwargs):
        cwd = Path(kwargs["cwd"])
        self.calls.append(
            {"cmd": cmd, **kwargs, "cwd_was_dir": cwd.is_dir(), "cwd_contents": sorted(os.listdir(cwd))}
        )
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def cli_client(run, **kw):
    clock = FakeClock()
    c = LLMClient(
        model=kw.pop("model", CLI_MODEL),
        provider="claude-cli",
        run=run,
        sleep=clock.sleep,
        clock=clock,
        **kw,
    )
    return c, clock


# --------------------------------------------------------------------------
# Choosing the provider per use
# --------------------------------------------------------------------------


def test_openrouter_is_the_default_pipeline_provider(cfg, tmp_path):
    env = env_file(tmp_path, OPENROUTER_API_KEY=KEY, OPENROUTER_MODEL="vendor/m")
    c = LLMClient.from_config(cfg, env_file=env, log_path=None)
    assert (c.provider, c.model, c.api_key, c.role) == ("openrouter", "vendor/m", KEY, "pipeline")
    assert c.problem is None


def test_groq_posts_to_groq_with_its_own_key_and_model(cfg, tmp_path):
    env = env_file(
        tmp_path, LLM_PROVIDER="groq", GROQ_API_KEY="gsk-test", GROQ_MODEL="llama-x",
        OPENROUTER_API_KEY=KEY, OPENROUTER_MODEL="vendor/m",
    )  # fmt: skip
    post = FakePost(ok(model="llama-x"))
    c = LLMClient.from_config(cfg, env_file=env, log_path=None, post=post)
    assert (c.provider, c.model, c.api_key) == ("groq", "llama-x", "gsk-test")

    r = c.call("Reply in JSON.", stage="commentary")
    (req,) = post.calls
    assert req["url"] == GROQ_URL == "https://api.groq.com/openai/v1/chat/completions"
    assert req["headers"]["Authorization"] == "Bearer gsk-test"
    assert req["json"] == {
        "model": "llama-x",
        "messages": [{"role": "user", "content": "Reply in JSON."}],
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
    }
    assert r.parsed == {"answer": 1} and c.records[-1].provider == "groq"


def test_groq_retries_429_like_openrouter():
    post = FakePost(http_error(429, headers={"Retry-After": "4"}), http_error(503), ok())
    clock = FakeClock()
    c = LLMClient(model="m", api_key="gsk", provider="groq", post=post, sleep=clock.sleep, clock=clock)
    assert c.call("x", stage="s").attempts == 3
    assert clock.sleeps == [4.0, 2.0]
    assert {call["url"] for call in post.calls} == {GROQ_URL}


def test_provider_name_is_case_insensitive(cfg, tmp_path):
    env = env_file(tmp_path, LLM_PROVIDER="Claude-CLI")
    assert LLMClient.from_config(cfg, env_file=env, log_path=None).provider == "claude-cli"


def test_environment_beats_env_file_for_provider(cfg, tmp_path, monkeypatch):
    env = env_file(tmp_path, LLM_PROVIDER="groq")
    monkeypatch.setenv("LLM_PROVIDER", "claude-cli")
    assert LLMClient.from_config(cfg, env_file=env, log_path=None).provider == "claude-cli"


def test_unknown_provider_fails_before_any_request(cfg, tmp_path):
    post, run = FakePost(), FakeRun()
    env = env_file(tmp_path, LLM_PROVIDER="anthropic-api")
    c = LLMClient.from_config(cfg, env_file=env, log_path=None, post=post, run=run)
    errors = []
    assert c.call("x", stage="commentary", errors=errors) is None
    assert post.calls == [] and run.calls == []
    assert "unknown provider 'anthropic-api'" in errors[0] and "LLM_PROVIDER" in errors[0]


def test_missing_groq_key_names_the_groq_variable(cfg, tmp_path):
    env = env_file(tmp_path, LLM_PROVIDER="groq", GROQ_MODEL="m", OPENROUTER_API_KEY=KEY)
    c = LLMClient.from_config(cfg, env_file=env, log_path=None, post=FakePost())
    assert c.api_key is None  # never borrows OpenRouter's key
    assert c.problem == "GROQ_API_KEY is not set (put it in .env)"


def test_judge_has_its_own_provider_and_model(cfg, tmp_path):
    env = env_file(
        tmp_path, LLM_PROVIDER="claude-cli", CLAUDE_CLI_MODEL="sonnet",
        JUDGE_PROVIDER="groq", JUDGE_MODEL="judge-model", GROQ_API_KEY="gsk", GROQ_MODEL="not-the-judge",
    )  # fmt: skip
    pipeline = LLMClient.from_config(cfg, env_file=env, log_path=None)
    judge = LLMClient.from_config(cfg, role="judge", env_file=env, log_path=None)
    assert (pipeline.provider, pipeline.model) == ("claude-cli", "sonnet")
    assert (judge.provider, judge.model, judge.api_key, judge.role) == ("groq", "judge-model", "gsk", "judge")
    assert judge.problem is None and pipeline.problem is None


def test_judge_never_falls_back_to_pipeline_settings(cfg, tmp_path):
    post = FakePost()
    env = env_file(tmp_path, OPENROUTER_API_KEY=KEY, OPENROUTER_MODEL="vendor/m")
    judge = LLMClient.from_config(cfg, role="judge", env_file=env, log_path=None, post=post)
    errors = []
    assert judge.call("x", stage="judge", errors=errors) is None
    assert post.calls == []
    assert "JUDGE_PROVIDER" in errors[0]

    # A provider but no JUDGE_MODEL: not OPENROUTER_MODEL, not llm.model.
    env = env_file(tmp_path, JUDGE_PROVIDER="openrouter", OPENROUTER_API_KEY=KEY, OPENROUTER_MODEL="vendor/m")
    judge = LLMClient.from_config(cfg, role="judge", env_file=env, log_path=None)
    assert judge.model is None and judge.problem == "no model: set JUDGE_MODEL"


def test_describe_never_shows_the_key():
    c = LLMClient(model="vendor/m", api_key=KEY)
    assert c.describe() == "openrouter (vendor/m)" and KEY not in c.describe()
    assert LLMClient(model=None, provider="claude-cli").describe() == "claude-cli (CLI default)"


# --------------------------------------------------------------------------
# The hosted rule: never the Claude login on a deployment others can reach
# --------------------------------------------------------------------------


@pytest.mark.parametrize("role", ["pipeline", "judge"])
def test_hosted_refuses_claude_cli(cfg, tmp_path, role):
    run = FakeRun(proc(cli_ok()))
    env = env_file(
        tmp_path, RISKPILOT_HOSTED="1", LLM_PROVIDER="claude-cli", JUDGE_PROVIDER="claude-cli", JUDGE_MODEL="sonnet"
    )
    c = LLMClient.from_config(cfg, role=role, env_file=env, log_path=None, run=run)
    errors = []
    assert c.call("x", stage="commentary", errors=errors) is None
    assert run.calls == []  # the CLI never started
    assert "RISKPILOT_HOSTED" in errors[0] and "never use the Claude login" in errors[0]


def test_hosted_still_allows_free_http_providers(cfg, tmp_path):
    env = env_file(tmp_path, RISKPILOT_HOSTED="true", LLM_PROVIDER="groq", GROQ_API_KEY="gsk", GROQ_MODEL="m")
    c = LLMClient.from_config(cfg, env_file=env, log_path=None, post=FakePost(ok()))
    assert c.hosted and c.problem is None
    assert c.call("x", stage="s") is not None


@pytest.mark.parametrize("value, hosted", [("1", True), ("yes", True), ("0", False), ("", False)])
def test_hosted_flag_values(cfg, tmp_path, value, hosted):
    env = env_file(tmp_path, RISKPILOT_HOSTED=value)
    assert LLMClient.from_config(cfg, env_file=env, log_path=None).hosted is hosted


# --------------------------------------------------------------------------
# claude-cli: the command
# --------------------------------------------------------------------------


def test_claude_cli_command_turns_every_tool_off_and_asks_for_json():
    run = FakeRun(proc(cli_ok()))
    c, _ = cli_client(run)
    c.call("PROMPT TEXT", stage="investigator")

    (call,) = run.calls
    cmd = call["cmd"]
    assert cmd[:2] == ["claude", "-p"]
    assert cmd[cmd.index("--output-format") + 1] == "json"
    assert cmd[cmd.index("--tools") + 1] == ""  # no built-in tools
    for flag in ("--strict-mcp-config", "--disable-slash-commands", "--safe-mode", "--no-session-persistence"):
        assert flag in cmd
    assert cmd[cmd.index("--model") + 1] == CLI_MODEL
    assert "JSON object" in cmd[cmd.index("--system-prompt") + 1]
    # Subscription login only: never the API-key-only minimal mode.
    assert "--bare" not in cmd and "--dangerously-skip-permissions" not in cmd


def test_claude_cli_prompt_goes_on_stdin_not_argv():
    run = FakeRun(proc(cli_ok()))
    c, _ = cli_client(run)
    c.call("SECRET PROMPT", stage="s")
    (call,) = run.calls
    assert call["input"] == "SECRET PROMPT"
    assert not any("SECRET PROMPT" in arg for arg in call["cmd"])
    assert call["text"] is True and call["capture_output"] is True
    assert call["timeout"] == llm_mod.CLI_TIMEOUT_SECONDS


def test_claude_cli_without_model_uses_cli_default():
    run = FakeRun(proc(cli_ok()))
    c, _ = cli_client(run, model=None)
    assert c.problem is None
    r = c.call("x", stage="s")
    assert "--model" not in run.calls[0]["cmd"]
    assert r.model == CLI_MODEL  # reported by the CLI


def test_claude_cli_system_message_joins_the_system_prompt():
    run = FakeRun(proc(cli_ok()))
    c, _ = cli_client(run)
    c.call([{"role": "system", "content": "Be terse."}, {"role": "user", "content": "Go."}], stage="s")
    (call,) = run.calls
    system = call["cmd"][call["cmd"].index("--system-prompt") + 1]
    assert system.startswith(llm_mod.CLI_SYSTEM_PROMPT) and system.endswith("Be terse.")
    assert call["input"] == "Go."


def test_claude_cli_runs_each_call_in_a_fresh_empty_temp_dir():
    run = FakeRun(proc(cli_ok()), proc(cli_ok()))
    c, _ = cli_client(run)
    c.call("x", stage="s")
    c.call("x", stage="s")

    dirs = [Path(call["cwd"]) for call in run.calls]
    for call, d in zip(run.calls, dirs):
        assert call["cwd_was_dir"] and call["cwd_contents"] == []  # no CLAUDE.md, nothing at all
        assert REPO not in d.parents and d != REPO
        assert not d.exists()  # removed after the call
    assert dirs[0] != dirs[1]


def test_claude_cli_environment_has_no_api_keys_or_parent_session(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-should-not-bill")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://elsewhere.example")
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    monkeypatch.setenv("GROQ_API_KEY", "gsk-secret")
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "parent-session")
    monkeypatch.setenv("CLAUDE_CODE_MESSAGING_SOCKET", "/tmp/parent.sock")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "subscription-token")
    run = FakeRun(proc(cli_ok()))
    c, _ = cli_client(run)
    c.call("x", stage="s")

    env = run.calls[0]["env"]
    assert not any(k.startswith("ANTHROPIC_") for k in env)
    for gone in ("OPENROUTER_API_KEY", "GROQ_API_KEY", "CLAUDECODE", "CLAUDE_CODE_SESSION_ID",
                 "CLAUDE_CODE_MESSAGING_SOCKET"):  # fmt: skip
        assert gone not in env
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "subscription-token"  # the subscription's own token
    assert env["PATH"] == os.environ["PATH"] and env["HOME"] == os.environ["HOME"]


# --------------------------------------------------------------------------
# claude-cli: the result
# --------------------------------------------------------------------------


def test_claude_cli_returns_result_tokens_and_model(tmp_path):
    run = FakeRun(proc(cli_ok('```json\n{"hypothesis": "market_wide"}\n```')))
    c, _ = cli_client(run, log_path=tmp_path / "calls.jsonl")
    r = c.call("x", stage="investigator")
    assert r.content.startswith("```json") and r.parsed == {"hypothesis": "market_wide"}
    assert r.model == CLI_MODEL  # the model with most output, not the side model
    assert (r.prompt_tokens, r.completion_tokens, r.attempts) == (123, 15, 1)

    (line,) = [json.loads(x) for x in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert line["provider"] == "claude-cli" and line["ok"] is True and line["stage"] == "investigator"


def test_claude_cli_prose_reply_is_not_a_failure():
    c, _ = cli_client(FakeRun(proc(cli_ok("Sure! Here it is."))))
    errors = []
    r = c.call("x", stage="s", errors=errors)
    assert r.parsed is None and errors == []  # the node decides (§17)


@pytest.mark.parametrize(
    "message",
    [
        "Claude AI usage limit reached|1765000000",
        "Invalid API key · Please run /login",
        "Not logged in · Please run /login",
        "Something nobody anticipated",
    ],
)
def test_claude_cli_terminal_errors_fail_at_once(message):
    run = FakeRun(proc(cli_error(message), returncode=1))
    c, clock = cli_client(run)
    errors = []
    assert c.call("x", stage="reviewer", errors=errors) is None
    assert len(run.calls) == 1 and clock.sleeps == []  # no usage spent on a retry
    assert "after 1 attempt" in errors[0] and message.split("|")[0][:30] in errors[0]


@pytest.mark.parametrize(
    "first",
    [
        proc(cli_error("API Error: 529 Overloaded"), returncode=1),
        proc(cli_error("API Error: Connection error.")),
        subprocess.TimeoutExpired(["claude"], 300),
        proc(stdout="partial outp"),
        proc(cli_ok("   ")),
    ],
)
def test_claude_cli_transient_failures_are_retried(first):
    run = FakeRun(first, proc(cli_ok()))
    c, clock = cli_client(run)
    r = c.call("x", stage="s")
    assert r is not None and r.attempts == 2
    assert clock.sleeps == [1.0]


def test_claude_cli_gives_up_after_three_attempts():
    run = FakeRun(*[proc(cli_error("API Error: 529 Overloaded"), returncode=1)] * 3)
    c, clock = cli_client(run)
    errors = []
    assert c.call("x", stage="commentary", errors=errors) is None
    assert len(run.calls) == 3 and clock.sleeps == [1.0, 2.0]
    assert "after 3 attempts" in errors[0] and "Overloaded" in errors[0]


def test_claude_cli_bad_exit_without_json_fails_with_stderr():
    run = FakeRun(proc(stdout="", stderr="error: unknown option '--safe-mode'", returncode=1))
    c, _ = cli_client(run)
    errors = []
    assert c.call("x", stage="s", errors=errors) is None
    assert len(run.calls) == 1
    assert "claude exited 1: error: unknown option '--safe-mode'" in errors[0]


def test_claude_cli_missing_binary_fails_at_once():
    c, _ = cli_client(FakeRun(FileNotFoundError("claude")))
    errors = []
    assert c.call("x", stage="s", errors=errors) is None
    assert "'claude' CLI is not on PATH" in errors[0]


def test_claude_cli_error_subtype_is_an_error():
    run = FakeRun(proc({"type": "result", "subtype": "error_max_turns", "is_error": False, "result": ""}))
    c, _ = cli_client(run)
    errors = []
    assert c.call("x", stage="s", errors=errors) is None
    assert "error_max_turns" in errors[0]


def test_subprocess_guard_catches_the_default_runner(no_network):
    """The guard really intercepts the default claude-cli runner."""
    c = LLMClient(model=CLI_MODEL, provider="claude-cli", sleep=lambda s: None, max_attempts=1)
    errors = []
    assert c.call("x", stage="s", errors=errors) is None
    assert no_network == ["claude"]
    no_network.clear()  # expected here; any other test reaching it fails


def test_openrouter_url_unchanged():
    assert OPENROUTER_URL == "https://openrouter.ai/api/v1/chat/completions"


def test_extra_body_reaches_the_http_request():
    """The eval judge bounds Groq's reasoning tokens through extra request fields."""
    post = FakePost(ok('{"score": 1}'))
    extra = {"reasoning_effort": "low", "max_completion_tokens": 1200}
    c = LLMClient(model="judge-model", api_key="gsk", provider="groq", post=post, log_path=None, extra_body=extra)
    assert c.call("x", stage="judge").parsed == {"score": 1}
    body = post.calls[0]["json"]
    assert body["reasoning_effort"] == "low" and body["max_completion_tokens"] == 1200
    assert body["model"] == "judge-model" and body["response_format"] == {"type": "json_object"}
