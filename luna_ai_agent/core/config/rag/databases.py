# databases.py

from typing import Literal
from pydantic import BaseModel


class Neo4jSettings(BaseModel):
    url: str = "bolt://localhost:7687"
    username: str = "neo4j"
    password: str | None = None
    database: str = "neo4j"


class QdrantSettings(BaseModel):
    url: str | None = None
    api_key: str | None = None


class GraphDatabaseSettings(BaseModel):
    backend: Literal["networkx", "neo4j"] = "networkx"
    neo4j: Neo4jSettings = Neo4jSettings()


class VectorDatabaseSettings(BaseModel):
    backend: Literal["nano", "qdrant"] = "nano"
    qdrant: QdrantSettings = QdrantSettings()


class KVDatabaseSettings(BaseModel):
    backend: Literal["json"] = "json"
