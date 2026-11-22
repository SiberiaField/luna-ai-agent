from luna_ai_agent.core.config import RAGSettings

from luna_ai_agent.rag.ragu.llm import create_ragu_llm
from luna_ai_agent.rag.ragu.embedder import create_ragu_embedder

from luna_ai_agent.rag.ragu.retriever import RAGURetriever
from luna_ai_agent.rag.ragu.knowledge_graph import build_knowledge_graph


def build_ragu_retriver(rag_settings: RAGSettings) -> RAGURetriever:
    llm = create_ragu_llm(rag_settings)
    embedder = create_ragu_embedder(rag_settings)
    knowledge_graph = build_knowledge_graph(llm, embedder, rag_settings)
    return RAGURetriever(llm, embedder, knowledge_graph)
