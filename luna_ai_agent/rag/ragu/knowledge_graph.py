from luna_ai_agent.core.config import RAGSettings

from ragu import StorageArguments
from ragu import KnowledgeGraph
from ragu.models.embedder import EmbedderOpenAI
from ragu.models.llm import LLMOpenAI


def build_knowledge_graph(
    llm: LLMOpenAI,
    embedder: EmbedderOpenAI,
    rag_settings: RAGSettings
) -> KnowledgeGraph:
    storage_settings = StorageArguments(
        ...
    )

    return KnowledgeGraph(
        llm=llm,
        embedder=embedder,
        storage_settings=storage_settings
    )
