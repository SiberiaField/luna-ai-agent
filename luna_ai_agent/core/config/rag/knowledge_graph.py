# knowledge_graph.py

from pathlib import Path
from pydantic import BaseModel, Field

from luna_ai_agent.core.config.rag.llm import RAGLLMSettings
from luna_ai_agent.core.config.rag.embedder import EmbedderSettings
from luna_ai_agent.core.config.rag.databases import (
    GraphDatabaseSettings,
    VectorDatabaseSettings,
    KVDatabaseSettings,
)


class KnowledgeGraphSettings(BaseModel):
    storage_path: Path

    graph: GraphDatabaseSettings = Field(
        default_factory=GraphDatabaseSettings
    )
    vector: VectorDatabaseSettings = Field(
        default_factory=VectorDatabaseSettings
    )
    kv: KVDatabaseSettings = Field(
        default_factory=KVDatabaseSettings
    )


class RAGSettings(BaseModel):
    llm: RAGLLMSettings = Field(
        default_factory=RAGLLMSettings
    )
    embedder: EmbedderSettings = Field(
        default_factory=EmbedderSettings
    )
    system: KnowledgeGraphSettings
    user: KnowledgeGraphSettings
