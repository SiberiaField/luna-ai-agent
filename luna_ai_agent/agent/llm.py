from langchain.chat_models import BaseChatModel
from langchain_ollama import ChatOllama

from luna_ai_agent.core.config.agent import AgentLLMSettings


def create_ollama_chat_model(settings: AgentLLMSettings) -> ChatOllama:
    return ChatOllama(
        model=settings.model,
        base_url=settings.base_url,
        temperature=settings.temperature,
        validate_model_on_init=False,
    )


def create_chat_model(settings: AgentLLMSettings) -> BaseChatModel:
    if settings.client_type == "ollama":
        return create_ollama_chat_model(settings)
    elif settings.client_type == "openai":
        # TODO: Add support for an openai client
        raise NotImplementedError("OpenAI client is not supported")
    elif settings.client_type == "vllm":
        # TODO: Add support for a vllm client
        raise NotImplementedError("vLLM client is not supported")
    else:
        raise ValueError("Provided type of client is not supported")
