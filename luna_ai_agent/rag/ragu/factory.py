from ragu import KnowledgeGraph

from luna_ai_agent.core.config.rag.llm import RAGLLMSettings
from luna_ai_agent.core.config.rag.embedder import EmbedderSettings
from luna_ai_agent.core.config.rag.knowledge_graph import KnowledgeGraphSettings

from luna_ai_agent.rag.ragu.llm import create_ragu_llm
from luna_ai_agent.rag.ragu.embedder import create_ragu_embedder
from luna_ai_agent.rag.ragu.storage import build_storage_arguments
from luna_ai_agent.rag.ragu.retriever import RAGURetriever


def build_ragu_retriver(
    llm_settings: RAGLLMSettings,
    embedder_settings: EmbedderSettings,
    knowledge_graph_settings: KnowledgeGraphSettings
) -> RAGURetriever:
    llm = create_ragu_llm(llm_settings)
    embedder = create_ragu_embedder(embedder_settings)
    storage_settings = build_storage_arguments(knowledge_graph_settings, embedding_dim=embedder_settings.dimensions)
    knowledge_graph = KnowledgeGraph(llm=llm, embedder=embedder, storage_settings=storage_settings)
    return RAGURetriever(llm, embedder, knowledge_graph)
