from luna_ai_agent.core.config.rag.embedder import EmbedderSettings

from ragu.models.openai import CachedAsyncOpenAI
from ragu.models.embedder import EmbedderOpenAI


def create_ragu_embedder(settings: EmbedderSettings) -> EmbedderOpenAI:
    embedder_client = CachedAsyncOpenAI(
        base_url=settings.base_url,
        api_key=settings.api_key,
    )

    return EmbedderOpenAI(
        client=embedder_client,
        model_name=settings.model_name,
        dim=settings.dimensions
    )
