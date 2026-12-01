"""LangSmith tracing, off unless a key is configured.

Every LLM call is traced by `corpgraph.llm`; wrap a pipeline step in `traced_step` and the calls it
makes show up nested under it.
"""

import os
from collections.abc import Callable
from typing import Any, TypeVar

from langsmith import traceable

from corpgraph.config import Settings

F = TypeVar("F", bound=Callable[..., Any])


def configure_tracing(settings: Settings) -> bool:
    """Turn tracing on if `CORPGRAPH_LANGSMITH_API_KEY` is set. Returns whether it is on.

    LangSmith reads its own `LANGSMITH_*` variables, so an explicit one in the environment wins
    over the setting.
    """
    key = settings.langsmith_api_key.get_secret_value()
    if not key:
        return False
    os.environ.setdefault("LANGSMITH_API_KEY", key)
    os.environ.setdefault("LANGSMITH_PROJECT", settings.langsmith_project)
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    if settings.langsmith_endpoint:
        os.environ.setdefault("LANGSMITH_ENDPOINT", settings.langsmith_endpoint)
    if settings.langsmith_workspace_id:
        os.environ.setdefault("LANGSMITH_WORKSPACE_ID", settings.langsmith_workspace_id)
    return os.environ["LANGSMITH_TRACING"].lower() == "true"


def traced_step(name: str, **options: Any) -> Callable[[F], F]:
    """Record a function (sync or async) as a named step in the trace. Free when tracing is off.

    `options` go to LangSmith's `traceable`; `process_inputs` / `process_outputs` say what a step
    records when its arguments are not plain data or its result is large."""
    return traceable(name=name, run_type="chain", **options)  # type: ignore[return-value]
