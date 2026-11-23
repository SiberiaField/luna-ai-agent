from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from luna_ai_agent.core.config.agent import AgentLLMSettings
from luna_ai_agent.core.config.rag.knowledge_graph import RAGSettings


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_nested_delimiter="__",
        extra="ignore",
        case_sensitive=False,
    )

    main_agent_llm: AgentLLMSettings = Field(
        default_factory=AgentLLMSettings
    )

    rag: RAGSettings = Field(
        default_factory=RAGSettings
    )
