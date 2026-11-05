"""The only module that calls an LLM provider. Everything else asks for an alias.

An alias ("fast", "smart", "vision") maps to an ordered list of models in settings. A call tries
them in order and returns the first answer, so a provider outage, a spent free-tier quota or a
retired model costs a fallback, not a failure.

What happens to an error, per model:
- timeout, dropped connection, 5xx: retried on the same model (`llm_retries`), then next model;
- anything else (rate limit, bad key, model retired, unsupported parameter, unusable output):
  straight to the next model. A rate limit lasts longer than a retry would wait.
"""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Generic, TypeVar

import litellm
import openai
from langsmith import trace
from pydantic import BaseModel, ValidationError

from corpgraph.config import Settings, get_settings
from corpgraph.tracing import configure_tracing, traced_step

logger = logging.getLogger("corpgraph.llm")

litellm.suppress_debug_info = True  # its "Give Feedback / Provider List" banner on every error
logging.getLogger("LiteLLM").setLevel(logging.WARNING)  # it logs every request at INFO

T = TypeVar("T", bound=BaseModel)
Messages = list[dict[str, Any]]

# Which setting holds the key for the provider named in front of a "provider/model" string.
PROVIDER_KEY_SETTINGS = {"groq": "groq_api_key", "gemini": "gemini_api_key"}

# Errors worth another try on the same model: the request itself was fine.
_TRANSIENT = (
    openai.APIConnectionError,  # includes timeouts
    openai.InternalServerError,
    litellm.ServiceUnavailableError,
    litellm.BadGatewayError,
)


class LLMError(Exception):
    """No model for the alias could answer."""


class LLMConfigError(LLMError):
    """Nothing to try: the alias is unknown, or none of its models has an API key."""


class _BadOutput(Exception):
    """The model answered, but not with usable output (empty, or not matching the schema)."""


@dataclass(frozen=True)
class Attempt:
    model: str
    error: str | None  # None for the attempt that worked
    seconds: float


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class LLMResult:
    alias: str
    model: str
    text: str
    usage: Usage
    # LiteLLM's list price for the tokens used, or None where it has no price for the model.
    # Free tiers bill nothing, so this is what the call would cost on a paid plan.
    cost_usd: float | None
    seconds: float
    attempts: list[Attempt] = field(default_factory=list)

    @property
    def fell_back(self) -> bool:
        return self.attempts[0].model != self.model


@dataclass
class Structured(Generic[T]):
    data: T
    call: LLMResult


CompletionFn = Callable[..., Awaitable[Any]]


class LLM:
    def __init__(
        self,
        settings: Settings,
        *,
        completion: CompletionFn | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._settings = settings
        # Injectable so tests can fail a provider on demand without a network.
        self._completion = completion or litellm.acompletion
        self._sleep = sleep
        self.tracing = configure_tracing(settings)

    # -- configuration ---------------------------------------------------------------------

    def _api_key(self, model: str) -> str:
        provider = model.split("/", 1)[0]
        setting = PROVIDER_KEY_SETTINGS.get(provider)
        return getattr(self._settings, setting).get_secret_value() if setting else ""

    def models_for(self, alias: str) -> list[str]:
        """The models an alias will try, in order, leaving out providers with no key."""
        configured = self._settings.llm_models.get(alias)
        if configured is None:
            raise LLMConfigError(
                f"Unknown model alias '{alias}' (known: {', '.join(self._settings.llm_models)})."
            )
        usable = [m for m in configured if self._api_key(m)]
        if not usable:
            raise LLMConfigError(
                f"No API key for any model of '{alias}' ({', '.join(configured)}); "
                "set CORPGRAPH_GROQ_API_KEY and/or CORPGRAPH_GEMINI_API_KEY."
            )
        return usable

    def _redact(self, text: str) -> str:
        for setting in PROVIDER_KEY_SETTINGS.values():
            secret = getattr(self._settings, setting).get_secret_value()
            if secret:
                text = text.replace(secret, "***")
        return text

    def _describe(self, exc: Exception) -> str:
        message = " ".join(str(exc).split())
        return self._redact(f"{type(exc).__name__}: {message[:300]}")

    # -- calls -----------------------------------------------------------------------------

    async def complete(
        self,
        alias: str,
        messages: Messages,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResult:
        """Free-text answer. `max_tokens` includes a reasoning model's hidden thinking."""
        result, _ = await self._run(alias, messages, None, max_tokens, temperature)
        return result

    async def structured(
        self,
        alias: str,
        messages: Messages,
        schema: type[T],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Structured[T]:
        """An answer validated against a pydantic model. Output that does not validate counts as
        a failed attempt, so the next model gets a go."""
        result, data = await self._run(alias, messages, schema, max_tokens, temperature)
        assert data is not None
        return Structured(data=data, call=result)

    async def _run(
        self,
        alias: str,
        messages: Messages,
        schema: type[T] | None,
        max_tokens: int | None,
        temperature: float | None,
    ) -> tuple[LLMResult, T | None]:
        models = self.models_for(alias)
        attempts: list[Attempt] = []
        started = time.perf_counter()

        for model in models:
            for try_number in range(self._settings.llm_retries + 1):
                began = time.perf_counter()
                try:
                    result, data = await self._attempt(
                        alias, model, messages, schema, max_tokens, temperature
                    )
                except (openai.APIError, _BadOutput) as exc:
                    attempts.append(
                        Attempt(model, self._describe(exc), time.perf_counter() - began)
                    )
                    logger.warning(
                        "llm alias=%s model=%s failed: %s", alias, model, attempts[-1].error
                    )
                    if isinstance(exc, _TRANSIENT) and try_number < self._settings.llm_retries:
                        await self._sleep(min(0.5 * 2**try_number, 4.0))
                        continue
                    break  # next model
                attempts.append(Attempt(model, None, time.perf_counter() - began))
                result.attempts = attempts
                result.seconds = time.perf_counter() - started
                self._log(result)
                return result, data

        failures = "; ".join(f"{a.model}: {a.error}" for a in attempts)
        raise LLMError(f"All models for '{alias}' failed. {failures}")

    async def _attempt(
        self,
        alias: str,
        model: str,
        messages: Messages,
        schema: type[T] | None,
        max_tokens: int | None,
        temperature: float | None,
    ) -> tuple[LLMResult, T | None]:
        provider, _, model_name = model.partition("/")
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "api_key": self._api_key(model),
            "timeout": self._settings.llm_timeout,
            # Retrying is this class's job, so it can fall back; LiteLLM must not retry on its own.
            "num_retries": 0,
        }
        # Left to the provider unless asked for: Gemini 3 warns that anything under 1.0 degrades
        # its reasoning, while Groq's models are fine either way.
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if schema is not None:
            kwargs["response_format"] = schema

        # One trace run per attempt, so a fallback shows as a failed run followed by a good one.
        with trace(
            f"llm:{alias}",
            run_type="llm",
            inputs={"messages": messages},
            metadata={
                "alias": alias,
                "ls_provider": provider,
                "ls_model_name": model_name,
                "ls_temperature": temperature,
            },
        ) as run:
            response = await self._completion(**kwargs)
            text = response.choices[0].message.content or ""
            usage = Usage(
                prompt_tokens=getattr(response.usage, "prompt_tokens", 0) or 0,
                completion_tokens=getattr(response.usage, "completion_tokens", 0) or 0,
            )
            run.set(
                usage_metadata={
                    "input_tokens": usage.prompt_tokens,
                    "output_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens,
                }
            )
            # Checked inside the run, so unusable output shows as a failed run in the trace.
            if not text.strip():
                raise _BadOutput("the model returned no text")
            data = None
            if schema is not None:
                try:
                    data = schema.model_validate_json(text)
                except ValidationError as exc:
                    raise _BadOutput(f"output does not match {schema.__name__}: {exc}") from exc
            run.end(outputs={"text": text, "model": getattr(response, "model", model)})

        result = LLMResult(
            alias=alias,
            model=model,
            text=text,
            usage=usage,
            cost_usd=self._cost(response),
            seconds=0.0,
        )
        return result, data

    @staticmethod
    def _cost(response: Any) -> float | None:
        # LiteLLM raises several different errors for models it has no price for (it has none for
        # Groq's gpt-oss, for one); no price is not a failure of the call.
        try:
            return float(litellm.completion_cost(completion_response=response))
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _log(result: LLMResult) -> None:
        cost = "n/a" if result.cost_usd is None else f"${result.cost_usd:.6f}"
        logger.info(
            "llm alias=%s model=%s tokens=%d+%d cost=%s latency=%.2fs attempts=%d",
            result.alias,
            result.model,
            result.usage.prompt_tokens,
            result.usage.completion_tokens,
            cost,
            result.seconds,
            len(result.attempts),
        )


@lru_cache
def get_llm() -> LLM:
    return LLM(get_settings())


@traced_step("llm-smoke-test")
async def _smoke(alias: str, prompt: str) -> LLMResult:
    return await get_llm().complete(alias, [{"role": "user", "content": prompt}], max_tokens=800)


def main() -> None:
    """`python -m corpgraph.llm [--alias fast] "prompt"`: one call, then what happened."""
    import argparse

    parser = argparse.ArgumentParser(description="Make one LLM call through the configured chain.")
    parser.add_argument("prompt", nargs="?", default="Reply with the single word: ready.")
    parser.add_argument("--alias", default="fast", help="fast, smart or vision (default: fast)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    llm = get_llm()
    print(f"alias {args.alias}: {' -> '.join(llm.models_for(args.alias))}")
    print(f"tracing: {'on' if llm.tracing else 'off (no CORPGRAPH_LANGSMITH_API_KEY)'}")
    result = asyncio.run(_smoke(args.alias, args.prompt))
    print(f"\n{result.text}\n")
    cost = "n/a" if result.cost_usd is None else f"${result.cost_usd:.6f}"
    print(
        f"model {result.model} | {result.usage.prompt_tokens}+{result.usage.completion_tokens} "
        f"tokens | cost {cost} | {result.seconds:.2f}s"
    )
    for attempt in result.attempts:
        print(f"  attempt {attempt.model}: {attempt.error or 'ok'} ({attempt.seconds:.2f}s)")


if __name__ == "__main__":
    main()
