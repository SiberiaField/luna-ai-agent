from typing import Any

from ragu.common.global_parameters import Settings as RAGUSettings
from ragu.graph.index import StorageArguments
from ragu.storage.kv_storage_adapters.json_storage import JsonKVStorage
from ragu.storage.graph_storage_adapters.networkx_adapter import NetworkXStorage
from ragu.storage.graph_storage_adapters.neo4j_adapter import Neo4jStorage
from ragu.storage.vdb_storage_adapters.nano_vdb import NanoVectorDBStorage
from ragu.storage.vdb_storage_adapters.qdrant_vdb import QdrantVectorDBStorage

from luna_ai_agent.core.config.rag.databases import (
    GraphDatabaseSettings,
    VectorDatabaseSettings,
    KVDatabaseSettings,
)
from luna_ai_agent.core.config.rag.knowledge_graph import (
    KnowledgeGraphSettings,
)


StorageConfig = tuple[type[Any], dict[str, Any]]


def build_graph_storage_config(settings: GraphDatabaseSettings) -> StorageConfig:
    if settings.backend == "networkx":
        # node_cls и edge_cls передаются самим RAGU.
        return NetworkXStorage, {}

    if settings.backend == "neo4j":
        if not settings.neo4j.password:
            raise ValueError(
                "Neo4j password must be configured."
            )

        return Neo4jStorage, {
            "uri": settings.neo4j.url,
            "user": settings.neo4j.username,
            "password": settings.neo4j.password,
            "database": settings.neo4j.database,
        }

    raise ValueError(
        f"Unsupported graph backend: {settings.backend}"
    )


def build_vector_storage_config(settings: VectorDatabaseSettings, *, embedding_dim: int) -> StorageConfig:
    if settings.backend == "nano":
        return NanoVectorDBStorage, {
            "embedding_dim": embedding_dim,
        }

    if settings.backend == "qdrant":
        if settings.qdrant.api_key and not settings.qdrant.url:
            raise ValueError(
                "Qdrant URL must be configured when using an API key."
            )

        return QdrantVectorDBStorage, {
            "embedding_dim": embedding_dim,
            "url": settings.qdrant.url,
            "api_key": settings.qdrant.api_key,
        }

    raise ValueError(
        f"Unsupported vector backend: {settings.backend}"
    )


def build_kv_storage_config(settings: KVDatabaseSettings) -> StorageConfig:
    if settings.backend == "json":
        return JsonKVStorage, {}

    raise ValueError(
        f"Unsupported KV backend: {settings.backend}"
    )


def build_storage_arguments(settings: KnowledgeGraphSettings, *, embedding_dim: int) -> StorageArguments:
    graph_type, graph_kwargs = build_graph_storage_config(
        settings.graph
    )

    vector_type, vector_kwargs = build_vector_storage_config(
        settings.vector,
        embedding_dim=embedding_dim,
    )

    kv_type, kv_kwargs = build_kv_storage_config(
        settings.kv
    )

    return StorageArguments(
        graph_backend_storage=graph_type,
        graph_storage_kwargs=graph_kwargs,

        vdb_storage_type=vector_type,
        vdb_storage_kwargs=vector_kwargs,

        kv_storage_type=kv_type,
        chunks_kv_storage_kwargs=dict(kv_kwargs),
        communities_kv_storage_kwargs=dict(kv_kwargs),
        summary_kv_storage_kwargs=dict(kv_kwargs),
    )


def configure_ragu_storage_path(settings: KnowledgeGraphSettings) -> None:
    storage_path = settings.storage_path.resolve()
    storage_path.mkdir(parents=True, exist_ok=True)

    RAGUSettings.storage_folder = str(storage_path)
    RAGUSettings.init_storage_folder()
