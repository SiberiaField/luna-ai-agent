from typing import override

from luna_ai_agent.rag.retriever import Retriever

from ragu import KnowledgeGraph, LocalSearchEngine
from ragu.models.embedder import EmbedderOpenAI
from ragu.models.llm import LLMOpenAI


class RAGURetriever(Retriever):
    def __init__(
        self,
        llm: LLMOpenAI,
        embedder: EmbedderOpenAI,
        knowledge_graph: KnowledgeGraph
    ):
        super().__init__()
        self._local_search_engine = LocalSearchEngine(
            llm=llm,
            knowledge_graph=knowledge_graph,
            embedder=embedder
        )

    @override
    async def local_search(self, *, query: str) -> str:
        local_search_retrieve = await self._local_search_engine.search(query)
        return local_search_retrieve.to_text()
