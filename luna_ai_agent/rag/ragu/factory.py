from typing import Tuple

from ragu.models.llm import LLMOpenAI
from ragu.models.embedder import EmbedderOpenAI

from luna_ai_agent.core.config.rag.knowledge_graph import KnowledgeGraphSettings

from luna_ai_agent.rag.ragu.retriever import RAGURetriever
from luna_ai_agent.rag.ragu.knowledge_graph import RAGUKnowledgeGraph
from luna_ai_agent.rag.docs_tools import DocumentParser


def build_ragu_pipeline(
    llm: LLMOpenAI,
    embedder: EmbedderOpenAI,
    embedder_dim: int,
    document_parser: DocumentParser,
    knowledge_graph_settings: KnowledgeGraphSettings
) -> Tuple[RAGUKnowledgeGraph, RAGURetriever]:
    ragu_knowledge_graph = RAGUKnowledgeGraph(
        llm,
        embedder,
        embedder_dim,
        document_parser,
        knowledge_graph_settings
    )

    ragu_retriever = RAGURetriever(
        llm,
        embedder,
        ragu_knowledge_graph.knowledge_graph
    )

    return ragu_knowledge_graph, ragu_retriever
