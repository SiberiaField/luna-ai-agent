from luna_ai_agent.core.config import RAGSettings

from ragu import KnowledgeGraph, LocalSearchEngine
from ragu.models.embedder import EmbedderOpenAI
from ragu.models.llm import LLMOpenAI
from ragu.models.openai import CachedAsyncOpenAI


class RAGURetriver:
    def __init__(
        self,
        llm: LLMOpenAI,
        knowledge_graph: KnowledgeGraph,
        embedder: EmbedderOpenAI
    ):
        self._local_search_engine = LocalSearchEngine(
            llm=llm,
            knowledge_graph=knowledge_graph,
            embedder=embedder
        )

    async def local_search(self, query: str):
        return await self._local_search_engine.a_search(query)


def build_retriver(settings: RAGSettings) -> RAGURetriver:
    llm_client = CachedAsyncOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
    )
    llm = LLMOpenAI(
        client=llm_client,
        model_name=settings.llm_model_name
    )

    embedder_client = CachedAsyncOpenAI(
        base_url=settings.embedder_base_url,
        api_key=settings.embedder_api_key,
    )
    embedder = EmbedderOpenAI(
        client=embedder_client,
        model_name=settings.embedder_model_name,
        dim=1536,
    )

    graph = build_knowledge_graph()

    return RAGURetriver(llm=llm, knowledge_graph=graph, embedder=embedder)
