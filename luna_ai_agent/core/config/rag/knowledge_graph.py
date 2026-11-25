from typing import Literal
from pathlib import Path
from pydantic import BaseModel, Field

from luna_ai_agent.core.config.rag.llm import RAGLLMSettings
from luna_ai_agent.core.config.rag.embedder import EmbedderSettings
from luna_ai_agent.core.config.rag.databases import (
    GraphDatabaseSettings,
    VectorDatabaseSettings,
    KVDatabaseSettings,
)


class ChunkerSettings(BaseModel):
    max_chunk_size: int = Field(
        default=1000,
        gt=0,
        description="Maximum chunk size in characters.",
    )
    overlap: int = Field(
        default=100,
        ge=0,
        description="Number of overlapping characters between chunks.",
    )


class ExtractorSettings(BaseModel):
    do_entity_validation: bool = True
    do_relation_validation: bool = True


class BuilderSettings(BaseModel):
    use_llm_summarization: bool = True
    use_clustering: bool = False
    build_only_vector_context: bool = False
    make_community_summary: bool = True
    remove_isolated_nodes: bool = True

    cluster_only_if_more_than: int = Field(
        default=10_000,
        ge=0,
    )
    summarize_only_if_more_than: int = Field(
        default=7,
        ge=0,
    )
    max_cluster_size: int = Field(
        default=128,
        gt=0,
    )
    random_seed: int = 42


class KnowledgeGraphSettings(BaseModel):
    storage_path: Path

    language: Literal["russian", "english"] = "russian"

    graph: GraphDatabaseSettings = Field(
        default_factory=GraphDatabaseSettings
    )
    vector: VectorDatabaseSettings = Field(
        default_factory=VectorDatabaseSettings
    )
    kv: KVDatabaseSettings = Field(
        default_factory=KVDatabaseSettings
    )

    chunker: ChunkerSettings = Field(
        default_factory=ChunkerSettings,
    )
    extractor: ExtractorSettings = Field(
        default_factory=ExtractorSettings,
    )
    builder: BuilderSettings = Field(
        default_factory=BuilderSettings,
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
