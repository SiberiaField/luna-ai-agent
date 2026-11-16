from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class RAGSettings(BaseSettings):
    qdrant_url: str = "https://xyz-example.eu-central.aws.cloud.qdrant.io"
    qdrant_api_key: str = "your-api-key"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = "dummy-api-token"
    llm_model_name: str = "gpt-4o-mini"
    embedder_base_url: str = "https://api.openai.com/v1"
    embedder_api_key: str = "dummy-api-token"
    embedder_model_name: str = "text-embedding-3-small"


class OllamaSettings(BaseSettings):
    base_url: str = "http://localhost:11434"
    model: str = "qwen3:14b"
    temperature: float = 0.2
    timeout: int = 120


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_nested_delimiter="__",
        extra="ignore",
    )

    ollama: OllamaSettings = Field(
        default_factory=OllamaSettings
    )

    external_knowlegde: RAGSettings = Field(
        default_factory=RAGSettings
    )
