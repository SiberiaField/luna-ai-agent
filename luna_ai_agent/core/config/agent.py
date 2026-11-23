from typing import Literal

from pydantic import BaseModel


class AgentLLMSettings(BaseModel):
    client_type: Literal["ollama", "openai", "vllm"] = "ollama"

    base_url: str = "http://localhost:11434"
    api_key: str | None = None
    model: str = "qwen3:14b"

    temperature: float = 0.2
    timeout: int = 120
