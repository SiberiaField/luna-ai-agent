from dataclasses import dataclass

from luna_ai_agent.core.config.settings import Settings
from luna_ai_agent.application.use_cases import (
    ChatUseCase,
    BuildKnowledgeGraphUseCase
)
from luna_ai_agent.agent.main_agent.factory import build_main_agent
from luna_ai_agent.rag.ragu.llm import create_ragu_llm
from luna_ai_agent.rag.ragu.embedder import create_ragu_embedder
from luna_ai_agent.rag.docs_tools import DocumentParser
from luna_ai_agent.rag.ragu.factory import build_ragu_pipeline


@dataclass
class ApplicationContainer:
    chat_use_case: ChatUseCase
    build_knowledge_graph_use_case: BuildKnowledgeGraphUseCase


def build_container(settings: Settings):
    ragu_llm = create_ragu_llm(settings.rag.llm)
    ragu_embedder = create_ragu_embedder(settings.rag.embedder)
    internal_knowledge_graph, internal_knowledge_retriever = build_ragu_pipeline(
        ragu_llm,
        ragu_embedder,
        DocumentParser(settings.rag.document_parser),
        settings.rag.embedder.dimensions,
        settings.rag.system
    )

    knowledge_graphs = {
        "system": internal_knowledge_graph
    }

    main_agent = build_main_agent(settings, internal_knowledge_retriever)

    return ApplicationContainer(
        chat_use_case=ChatUseCase(main_agent),
        build_knowledge_graph_use_case=BuildKnowledgeGraphUseCase(knowledge_graphs)
    )
