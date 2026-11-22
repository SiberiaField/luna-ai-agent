from typing import Literal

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


class AgentLLMSettings(BaseSettings):
    # Common settings
    client_type: Literal["ollama", "openai", "vllm"] = "ollama"
    base_url: str = "http://localhost:11434"
    model: str = "qwen3:14b"
    # Ollama settings
    temperature: float = 0.2
    timeout: int = 120
    # TODO: Add support for openai and vllm clients


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_nested_delimiter="__",
        extra="ignore",
    )

    main_agent_llm: AgentLLMSettings = Field(
        default_factory=AgentLLMSettings
    )

    external_knowlegde: RAGSettings = Field(
        default_factory=RAGSettings
    )
