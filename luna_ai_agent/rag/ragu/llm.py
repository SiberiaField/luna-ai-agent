from luna_ai_agent.core.config.rag.llm import RAGLLMSettings

from ragu.models.llm import LLMOpenAI
from ragu.models.openai import CachedAsyncOpenAI


def create_ragu_llm(settings: RAGLLMSettings) -> LLMOpenAI:
    llm_client = CachedAsyncOpenAI(
        base_url=settings.base_url,
        api_key=settings.api_key,
    )

    return LLMOpenAI(
        client=llm_client,
        model_name=settings.model_name
    )
