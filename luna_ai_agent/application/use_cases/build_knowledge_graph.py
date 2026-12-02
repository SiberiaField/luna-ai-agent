from typing import List, Dict

from luna_ai_agent.application.ports import KnowledgeGraphPort


class BuildKnowledgeGraphUseCase:
    def __init__(
        self,
        knowledge_graphs: Dict[str, KnowledgeGraphPort]
    ) -> None:
        self._knowledge_graphs = knowledge_graphs

    @property
    def knowledge_graphs(self) -> Dict[str, KnowledgeGraphPort]:
        return self._knowledge_graphs

    async def build_from_docs(self, graph_name: str, documents: List[str]) -> None:
        await self._knowledge_graphs[graph_name].build_from_docs(documents=documents)

    async def build_from_source(self, graph_name: str) -> None:
        await self._knowledge_graphs[graph_name].build_from_source()
