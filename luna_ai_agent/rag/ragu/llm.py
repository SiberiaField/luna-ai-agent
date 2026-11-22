from luna_ai_agent.core.config import RAGSettings

from ragu.models.llm import LLMOpenAI
from ragu.models.openai import CachedAsyncOpenAI


def create_ragu_llm(rag_settings: RAGSettings) -> LLMOpenAI:
    llm_client = CachedAsyncOpenAI(
        base_url=rag_settings.llm_base_url,
        api_key=rag_settings.llm_api_key,
    )

    return LLMOpenAI(
        client=llm_client,
        model_name=rag_settings.llm_model_name
    )
