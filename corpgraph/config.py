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


@lru_cache
def get_settings() -> Settings:
    return Settings()
