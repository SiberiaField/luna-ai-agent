from langchain_ollama import ChatOllama

from luna_ai_agent.core.config import OllamaSettings


def create_chat_model(settings: OllamaSettings) -> ChatOllama:
    return ChatOllama(
        model=settings.model,
        base_url=settings.base_url,
        temperature=settings.temperature,
        validate_model_on_init=False,
    )
