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

    cache_dir: str = ".cache"


@lru_cache
def get_settings() -> Settings:
    return Settings()
