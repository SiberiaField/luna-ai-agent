from luna_ai_agent.core.config import RAGSettings

from ragu.models.openai import CachedAsyncOpenAI
from ragu.models.embedder import EmbedderOpenAI


def create_ragu_embedder(rag_settings: RAGSettings) -> EmbedderOpenAI:
    embedder_client = CachedAsyncOpenAI(
        base_url=rag_settings.embedder_base_url,
        api_key=rag_settings.embedder_api_key,
    )

    return EmbedderOpenAI(
        client=embedder_client,
        model_name=rag_settings.embedder_model_name,
        dim=1536,
    )
