from pydantic import BaseModel, Field

from luna_ai_agent.core.config.rag.llm import RAGLLMSettings
from luna_ai_agent.core.config.rag.embedder import EmbedderSettings
from luna_ai_agent.core.config.rag.document_parser import DocumentParserSettings
from luna_ai_agent.core.config.rag.knowledge_graph import KnowledgeGraphSettings


class RAGSettings(BaseModel):
    llm: RAGLLMSettings = Field(
        default_factory=RAGLLMSettings
    )
    embedder: EmbedderSettings = Field(
        default_factory=EmbedderSettings
    )
    document_parser: DocumentParserSettings = Field(
        default_factory=DocumentParserSettings
    )
    system: KnowledgeGraphSettings
    user: KnowledgeGraphSettings
