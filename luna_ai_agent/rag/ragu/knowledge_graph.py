from typing import List, override

from ragu import BuilderArguments, KnowledgeGraph, SimpleChunker
from ragu.models.llm import LLMOpenAI
from ragu.models.embedder import EmbedderOpenAI
from ragu.triplet import TwoStageArtifactsExtractorLLM

from luna_ai_agent.application.ports.knowledge_graph import KnowledgeGraphPort, GraphStatus
from luna_ai_agent.core.config.rag.knowledge_graph import KnowledgeGraphSettings
from luna_ai_agent.rag.ragu.storage import build_storage_arguments, configure_ragu_storage_path
from luna_ai_agent.rag.docs_tools import DocumentParser


class RAGUKnowledgeGraph(KnowledgeGraphPort):
    def __init__(
        self,
        llm: LLMOpenAI,
        embedder: EmbedderOpenAI,
        embedder_dim: int,
        document_parser: DocumentParser,
        knowledge_graph_settings: KnowledgeGraphSettings
    ) -> None:
        super.__init__()
        self._llm = llm
        self._embedder = embedder
        self._settings = knowledge_graph_settings
        self._document_parser = document_parser

        configure_ragu_storage_path(self._settings)
        self._chunker = self._build_chunker()
        self._artifact_extractor = self._build_extractor()
        self._builder_settings = self._build_builder_settings()

        storage_settings = build_storage_arguments(
            knowledge_graph_settings,
            embedding_dim=embedder_dim,
        )

        self._knowledge_graph = KnowledgeGraph(
            llm=self._llm,
            embedder=self._embedder,
            chunker=self._chunker,
            artifact_extractor=self._artifact_extractor,
            builder_settings=self._builder_settings,
            storage_settings=storage_settings,
            language=self._settings.language,
        )

    def _build_chunker(self) -> SimpleChunker:
        settings = self._settings.chunker

        if settings.overlap >= settings.max_chunk_size:
            raise ValueError(
                "Chunk overlap must be smaller than max chunk size."
            )

        return SimpleChunker(
            max_chunk_size=settings.max_chunk_size,
            overlap=settings.overlap,
        )

    def _build_extractor(self) -> TwoStageArtifactsExtractorLLM:
        settings = self._settings.extractor

        return TwoStageArtifactsExtractorLLM(
            llm=self._llm,
            do_entity_validation=settings.do_entity_validation,
            do_relation_validation=settings.do_relation_validation,
        )

    def _build_builder_settings(self) -> BuilderArguments:
        settings = self._settings.builder

        return BuilderArguments(
            use_llm_summarization=settings.use_llm_summarization,
            use_clustering=settings.use_clustering,
            build_only_vector_context=settings.build_only_vector_context,
            make_community_summary=settings.make_community_summary,
            remove_isolated_nodes=settings.remove_isolated_nodes,
            cluster_only_if_more_than=settings.cluster_only_if_more_than,
            summarize_only_if_more_than=settings.summarize_only_if_more_than,
            max_cluster_size=settings.max_cluster_size,
            random_seed=settings.random_seed,
        )

    @property
    def knowledge_graph(self) -> KnowledgeGraph:
        return self._knowledge_graph

    @property
    def settings(self) -> KnowledgeGraphSettings:
        return self._settings

    @override
    def get_graph_status(self) -> GraphStatus:
        raise NotImplementedError(
            """Currently you can't get graph status from RAGU graphs
            because this method isn't implemented"""
        )

    @override
    async def build_from_docs(self, *, documents: List[str]) -> None:
        if not documents:
            raise ValueError("Documents must not be empty.")

        await self._knowledge_graph.build_from_docs(documents)

    @override
    async def build_from_source(self) -> None:
        documents = self._document_parser.parse_docs(self._settings.source_path)
        await self.build_from_docs(documents=documents)
