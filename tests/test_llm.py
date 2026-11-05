import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import litellm
import pytest
from langsmith import Client, tracing_context
from pydantic import BaseModel

from corpgraph import llm as llm_module
from corpgraph.config import Settings
from corpgraph.llm import LLM, LLMConfigError, LLMError

GROQ = "groq/openai/gpt-oss-20b"
GEMINI = "gemini/gemini-3.5-flash"
GROQ_KEY = "gsk_test_groq_secret"
GEMINI_KEY = "AIza_test_gemini_secret"


class Plan(BaseModel):
    intent: str
    year: int | None


def settings(**overrides) -> Settings:
    values = {
        "groq_api_key": GROQ_KEY,
        "gemini_api_key": GEMINI_KEY,
        "llm_models": {"fast": [GROQ, GEMINI], "vision": [GEMINI]},
        "llm_retries": 1,
        "llm_timeout": 12.0,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def reply(text: str, prompt_tokens: int = 10, completion_tokens: int = 5):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
        model="served-model",
    )


class FakeProvider:
    """A stand-in for litellm.acompletion. `script` maps a model to what its calls do, in order;
    each step is a reply or an exception to raise. The last step repeats."""

    def __init__(self, script: dict):
        self.script = script
        self.calls: list[dict] = []

    async def __call__(self, **kwargs):
        self.calls.append(kwargs)
        steps = self.script[kwargs["model"]]
        used = sum(1 for c in self.calls if c["model"] == kwargs["model"])
        step = steps[min(used, len(steps)) - 1]
        if isinstance(step, Exception):
            raise step
        return step

    def models_called(self) -> list[str]:
        return [c["model"] for c in self.calls]


def make(script: dict, **overrides):
    provider = FakeProvider(script)
    sleeps: list[float] = []

    async def sleep(seconds: float) -> None:
        sleeps.append(seconds)

    return LLM(settings(**overrides), completion=provider, sleep=sleep), provider, sleeps


def rate_limited(model: str = GROQ):
    return litellm.RateLimitError("429 quota exceeded", llm_provider="groq", model=model)


def unavailable(model: str = GROQ):
    return litellm.ServiceUnavailableError("503 high demand", llm_provider="gemini", model=model)


MESSAGES = [{"role": "user", "content": "hi"}]


@pytest.fixture(autouse=True)
def _tracing_off():
    # A LANGSMITH_TRACING in the developer's shell must not send test calls anywhere.
    with tracing_context(enabled=False):
        yield


# -- fallback ------------------------------------------------------------------------------


async def test_first_model_answers_and_gets_its_own_key_and_the_configured_timeout():
    llm, provider, _ = make({GROQ: [reply("hello")]})
    result = await llm.complete("fast", MESSAGES)
    assert result.text == "hello"
    assert result.model == GROQ
    assert not result.fell_back
    assert provider.models_called() == [GROQ]
    call = provider.calls[0]
    assert call["api_key"] == GROQ_KEY
    assert call["timeout"] == 12.0
    # Retries are the wrapper's job; LiteLLM must not retry behind its back.
    assert call["num_retries"] == 0
    assert not {"response_format", "max_tokens", "temperature"} & call.keys()


async def test_rate_limit_falls_straight_to_the_next_provider_without_retrying():
    llm, provider, sleeps = make({GROQ: [rate_limited()], GEMINI: [reply("from gemini")]})
    result = await llm.complete("fast", MESSAGES)
    assert result.text == "from gemini"
    assert result.model == GEMINI
    assert result.fell_back
    assert provider.models_called() == [GROQ, GEMINI]
    assert provider.calls[1]["api_key"] == GEMINI_KEY
    assert sleeps == []
    assert [a.model for a in result.attempts] == [GROQ, GEMINI]
    assert "RateLimitError" in result.attempts[0].error
    assert result.attempts[1].error is None


async def test_transient_error_is_retried_on_the_same_model_after_a_pause():
    llm, provider, sleeps = make({GROQ: [unavailable(), reply("second try")]})
    result = await llm.complete("fast", MESSAGES)
    assert result.text == "second try"
    assert result.model == GROQ
    assert provider.models_called() == [GROQ, GROQ]
    assert sleeps == [0.5]
    assert len(result.attempts) == 2 and not result.fell_back


async def test_timeout_and_dropped_connection_count_as_transient():
    for error in (
        litellm.Timeout("timed out", model=GROQ, llm_provider="groq"),
        litellm.APIConnectionError("connection reset", llm_provider="groq", model=GROQ),
    ):
        llm, provider, _ = make({GROQ: [error, reply("ok")]})
        assert (await llm.complete("fast", MESSAGES)).model == GROQ
        assert provider.models_called() == [GROQ, GROQ]


async def test_a_transient_error_that_persists_falls_back_after_the_retries():
    llm, provider, sleeps = make({GROQ: [unavailable()], GEMINI: [reply("saved")]}, llm_retries=2)
    result = await llm.complete("fast", MESSAGES)
    assert result.model == GEMINI
    assert provider.models_called() == [GROQ, GROQ, GROQ, GEMINI]
    assert sleeps == [0.5, 1.0]


@pytest.mark.parametrize(
    "error",
    [
        litellm.NotFoundError("model retired", model=GROQ, llm_provider="groq"),
        litellm.AuthenticationError("bad key", llm_provider="groq", model=GROQ),
        litellm.BadRequestError("unsupported parameter", model=GROQ, llm_provider="groq"),
    ],
    ids=["retired model", "bad key", "bad request"],
)
async def test_other_errors_skip_to_the_next_model_without_retrying(error):
    llm, provider, sleeps = make({GROQ: [error], GEMINI: [reply("ok")]})
    result = await llm.complete("fast", MESSAGES)
    assert result.model == GEMINI
    assert provider.models_called() == [GROQ, GEMINI]
    assert sleeps == []


async def test_every_model_failing_raises_one_error_naming_each_failure():
    llm, _, _ = make(
        {
            GROQ: [rate_limited()],
            GEMINI: [litellm.NotFoundError("gone", model=GEMINI, llm_provider="gemini")],
        }
    )
    with pytest.raises(LLMError) as raised:
        await llm.complete("fast", MESSAGES)
    message = str(raised.value)
    assert GROQ in message and GEMINI in message
    assert "RateLimitError" in message and "NotFoundError" in message


async def test_api_keys_never_appear_in_errors_or_logs(caplog):
    leaky = litellm.AuthenticationError(
        f"Incorrect API key provided: {GROQ_KEY}", llm_provider="groq", model=GROQ
    )
    llm, _, _ = make(
        {
            GROQ: [leaky],
            GEMINI: [
                litellm.AuthenticationError(
                    f"key {GEMINI_KEY}", llm_provider="gemini", model=GEMINI
                )
            ],
        }
    )
    with caplog.at_level(logging.DEBUG, logger="corpgraph.llm"), pytest.raises(LLMError) as raised:
        await llm.complete("fast", MESSAGES)
    for secret in (GROQ_KEY, GEMINI_KEY):
        assert secret not in str(raised.value)
        assert secret not in caplog.text
    assert "***" in str(raised.value)


# -- configuration -------------------------------------------------------------------------


async def test_a_provider_without_a_key_is_skipped():
    llm, provider, _ = make({GEMINI: [reply("only gemini")]}, groq_api_key="")
    assert llm.models_for("fast") == [GEMINI]
    result = await llm.complete("fast", MESSAGES)
    assert result.model == GEMINI
    assert provider.models_called() == [GEMINI]
    # Skipped, not failed: nothing to report as a fallback.
    assert not result.fell_back


async def test_no_usable_key_is_a_config_error_not_an_upstream_failure():
    llm, provider, _ = make({}, groq_api_key="", gemini_api_key="")
    with pytest.raises(LLMConfigError, match="CORPGRAPH_GROQ_API_KEY"):
        await llm.complete("fast", MESSAGES)
    assert provider.calls == []


async def test_unknown_alias_lists_the_known_ones():
    llm, _, _ = make({})
    with pytest.raises(LLMConfigError, match="fast, vision"):
        await llm.complete("smart", MESSAGES)


async def test_vision_alias_has_only_gemini_by_default():
    defaults = Settings(_env_file=None).llm_models
    assert set(defaults) == {"fast", "smart", "vision"}
    assert all(m.startswith("gemini/") for m in defaults["vision"])
    # Every default must be usable with the two supported providers.
    for models in defaults.values():
        assert all(m.split("/")[0] in llm_module.PROVIDER_KEY_SETTINGS for m in models)


async def test_max_tokens_and_temperature_are_passed_through():
    llm, provider, _ = make({GROQ: [reply("x")]})
    await llm.complete("fast", MESSAGES, max_tokens=99, temperature=0.3)
    assert provider.calls[0]["max_tokens"] == 99
    assert provider.calls[0]["temperature"] == 0.3


# -- structured output ---------------------------------------------------------------------


async def test_structured_output_is_validated_into_the_schema():
    llm, provider, _ = make({GROQ: [reply('{"intent": "ownership", "year": 2012}')]})
    result = await llm.structured("fast", MESSAGES, Plan)
    assert result.data == Plan(intent="ownership", year=2012)
    assert result.call.model == GROQ
    assert provider.calls[0]["response_format"] is Plan


@pytest.mark.parametrize(
    "bad",
    ["not json at all", '{"intent": "ownership"}', '{"intent": 5, "year": "x"}', "   "],
    ids=["prose", "missing field", "wrong types", "empty"],
)
async def test_unusable_structured_output_counts_as_a_failure_and_falls_back(bad):
    llm, provider, sleeps = make(
        {GROQ: [reply(bad)], GEMINI: [reply('{"intent": "officers", "year": null}')]}
    )
    result = await llm.structured("fast", MESSAGES, Plan)
    assert result.data.intent == "officers"
    assert provider.models_called() == [GROQ, GEMINI]
    assert sleeps == []  # a malformed answer is not retried on the same model
    assert result.call.fell_back
    assert result.call.attempts[0].error is not None


async def test_structured_output_failing_everywhere_raises():
    llm, _, _ = make({GROQ: [reply("nope")], GEMINI: [reply("still nope")]})
    with pytest.raises(LLMError, match="does not match Plan"):
        await llm.structured("fast", MESSAGES, Plan)


# -- usage, cost, logging ------------------------------------------------------------------


async def test_usage_is_reported_and_cost_is_none_for_a_model_litellm_cannot_price():
    llm, _, _ = make({GROQ: [reply("x", prompt_tokens=120, completion_tokens=30)]})
    result = await llm.complete("fast", MESSAGES)
    assert (result.usage.prompt_tokens, result.usage.completion_tokens) == (120, 30)
    assert result.usage.total_tokens == 150
    assert result.cost_usd is None  # the fake response is not something LiteLLM can price
    assert result.seconds >= 0


async def test_cost_comes_from_litellm_when_it_has_a_price(monkeypatch):
    monkeypatch.setattr(litellm, "completion_cost", lambda **_: 0.00042)
    llm, _, _ = make({GROQ: [reply("x")]})
    assert (await llm.complete("fast", MESSAGES)).cost_usd == pytest.approx(0.00042)


async def test_each_call_logs_model_tokens_cost_and_latency(caplog):
    llm, _, _ = make({GROQ: [reply("x", prompt_tokens=7, completion_tokens=3)]})
    with caplog.at_level(logging.INFO, logger="corpgraph.llm"):
        await llm.complete("fast", MESSAGES)
    line = next(r.getMessage() for r in caplog.records if r.levelno == logging.INFO)
    assert f"alias=fast model={GROQ} tokens=7+3 cost=n/a" in line
    assert "latency=" in line


async def test_a_fallback_is_logged_as_a_warning(caplog):
    llm, _, _ = make({GROQ: [rate_limited()], GEMINI: [reply("x")]})
    with caplog.at_level(logging.INFO, logger="corpgraph.llm"):
        await llm.complete("fast", MESSAGES)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and GROQ in warnings[0] and "RateLimitError" in warnings[0]


# -- tracing -------------------------------------------------------------------------------


def posted_runs(client: MagicMock) -> list[dict]:
    """Every run sent to the fake LangSmith client, merged with its later update."""
    runs: dict[str, dict] = {}
    for call in client.create_run.call_args_list:
        runs[str(call.kwargs["id"])] = dict(call.kwargs)
    for call in client.update_run.call_args_list:
        run_id = str(call.args[0]) if call.args else str(call.kwargs["run_id"])
        runs.setdefault(run_id, {}).update({k: v for k, v in call.kwargs.items() if v is not None})
    return list(runs.values())


async def test_every_attempt_is_a_trace_run_so_a_fallback_shows_as_failed_then_good():
    client = MagicMock(spec=Client)
    llm, _, _ = make(
        {GROQ: [rate_limited()], GEMINI: [reply("traced", prompt_tokens=8, completion_tokens=2)]}
    )
    with tracing_context(enabled=True, client=client):
        await llm.complete("fast", MESSAGES)

    runs = posted_runs(client)
    assert [r["name"] for r in runs] == ["llm:fast", "llm:fast"]
    assert all(r["run_type"] == "llm" for r in runs)
    failed, good = runs
    assert "RateLimitError" in failed["error"]
    assert good.get("error") is None
    assert failed["extra"]["metadata"]["ls_model_name"] == "openai/gpt-oss-20b"
    assert failed["extra"]["metadata"]["ls_provider"] == "groq"
    assert good["extra"]["metadata"]["ls_model_name"] == "gemini-3.5-flash"
    assert good["outputs"]["text"] == "traced"
    assert good["extra"]["metadata"]["usage_metadata"] == {
        "input_tokens": 8,
        "output_tokens": 2,
        "total_tokens": 10,
    }


async def test_unusable_output_is_recorded_as_a_failed_run():
    client = MagicMock(spec=Client)
    llm, _, _ = make({GROQ: [reply("garbage")], GEMINI: [reply('{"intent": "x", "year": 1}')]})
    with tracing_context(enabled=True, client=client):
        await llm.structured("fast", MESSAGES, Plan)
    first, second = posted_runs(client)
    assert "does not match Plan" in first["error"]
    assert second.get("error") is None


async def test_nothing_is_sent_when_tracing_is_off():
    client = MagicMock(spec=Client)
    llm, _, _ = make({GROQ: [reply("x")]})
    with tracing_context(enabled=False, client=client):
        await llm.complete("fast", MESSAGES)
    client.create_run.assert_not_called()


def test_tracing_settings_reach_the_environment_langsmith_reads(monkeypatch):
    from corpgraph.tracing import configure_tracing

    for name in (
        "LANGSMITH_API_KEY",
        "LANGSMITH_PROJECT",
        "LANGSMITH_TRACING",
        "LANGSMITH_ENDPOINT",
        "LANGSMITH_WORKSPACE_ID",
    ):
        monkeypatch.delenv(name, raising=False)

    assert configure_tracing(settings(langsmith_api_key="")) is False  # no key: nothing set
    import os

    assert "LANGSMITH_API_KEY" not in os.environ

    on = settings(
        langsmith_api_key="lsv2_pt_x",
        langsmith_endpoint="https://eu.api.smith.langchain.com",
        langsmith_workspace_id="ws-1",
    )
    assert configure_tracing(on) is True
    assert os.environ["LANGSMITH_ENDPOINT"] == "https://eu.api.smith.langchain.com"
    assert os.environ["LANGSMITH_WORKSPACE_ID"] == "ws-1"
    assert os.environ["LANGSMITH_PROJECT"] == "corpgraph"
