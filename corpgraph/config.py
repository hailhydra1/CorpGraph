from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings, read from environment variables or a local `.env` file."""

    model_config = SettingsConfigDict(env_file=".env", env_prefix="CORPGRAPH_", extra="ignore")

    # Free key from https://developer.company-information.service.gov.uk/
    ch_api_key: SecretStr = SecretStr("")
    ch_api_base_url: str = "https://api.company-information.service.gov.uk"
    ch_document_api_base_url: str = "https://document-api.company-information.service.gov.uk"

    # Published limit is 600 requests per 5 minutes; stay comfortably under it.
    ch_rate_limit_requests: int = 500
    ch_rate_limit_window: float = 300.0
    ch_cache_ttl: float = 24 * 3600.0
    # Set to a directory to save every live response there as a JSON test fixture.
    ch_record_fixtures_dir: str = ""

    cache_dir: str = ".cache"

    # LLM providers (free tiers: https://console.groq.com/keys, https://aistudio.google.com/apikey).
    # A provider with no key is skipped, so the chain below degrades to whatever is configured.
    groq_api_key: SecretStr = SecretStr("")
    gemini_api_key: SecretStr = SecretStr("")
    # Alias -> models to try in order, as LiteLLM "provider/model" names. Override with JSON, e.g.
    # CORPGRAPH_LLM_MODELS='{"fast": ["groq/openai/gpt-oss-20b"], ...}'. Groq has no vision model.
    llm_models: dict[str, list[str]] = {
        "fast": ["groq/openai/gpt-oss-20b", "gemini/gemini-3.5-flash"],
        "smart": ["groq/openai/gpt-oss-120b", "gemini/gemini-3.5-flash"],
        "vision": ["gemini/gemini-3.5-flash"],
    }
    llm_timeout: float = 60.0
    # Extra tries on the same model after a timeout, dropped connection or 5xx. Rate limits and
    # every other error go straight to the next model instead.
    llm_retries: int = 1

    # Optional LangSmith tracing; off unless a key is set.
    langsmith_api_key: SecretStr = SecretStr("")
    langsmith_project: str = "corpgraph"
    # Empty means LangSmith's US endpoint. EU accounts: https://eu.api.smith.langchain.com
    langsmith_endpoint: str = ""
    # Only needed for a key that belongs to an organisation with several workspaces.
    langsmith_workspace_id: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
