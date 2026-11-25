from dataclasses import dataclass

from luna_ai_agent.core.config.settings import Settings
from luna_ai_agent.application.use_cases import ChatUseCase
from luna_ai_agent.agent.main_agent.factory import build_main_agent
from luna_ai_agent.rag.ragu.llm import create_ragu_llm
from luna_ai_agent.rag.ragu.embedder import create_ragu_embedder
from luna_ai_agent.rag.ragu.factory import build_ragu_pipeline


@dataclass
class ApplicationContainer:
    chat_use_case: ChatUseCase


def build_container(settings: Settings):
    ragu_llm = create_ragu_llm(settings.rag.llm)
    ragu_embedder = create_ragu_embedder(settings.rag.embedder)
    internal_knowledge_graph, internal_knowledge_retriever = build_ragu_pipeline(
        ragu_llm,
        ragu_embedder,
        settings.rag.embedder.dimensions,
        settings.rag.system
    )

    # TODO: create function for checking and building internal knowledge graph
    # build_internal_knowledge_graph()

    main_agent = build_main_agent(settings, internal_knowledge_retriever)
    return ApplicationContainer(
        chat_use_case=ChatUseCase(main_agent)
    )
