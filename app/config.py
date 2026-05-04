from functools import lru_cache

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    groq_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("GROQ_API_KEY", "groq_api_key"),
    )
    groq_model: str = Field(
        default="llama-3.1-8b-instant",
        validation_alias=AliasChoices("GROQ_MODEL", "groq_model"),
    )
    api_secret_handshake_key: str = Field(
        default="",
        validation_alias=AliasChoices(
            "API_SECRET_HANDSHAKE_KEY",
            "api_secret_handshake_key",
        ),
    )

    data_dir: str = "data"
    expenses_file: str = "expenses.csv"
    known_entities_file: str = "known_entities.json"

    # Logging: DEBUG shows redacted SMS text and snippet previews; INFO is flow-only.
    log_level: str = Field(
        default="DEBUG",
        validation_alias=AliasChoices("LOG_LEVEL", "log_level"),
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
