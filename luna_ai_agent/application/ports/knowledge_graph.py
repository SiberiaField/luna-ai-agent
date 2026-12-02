from abc import ABC, abstractmethod
from enum import Enum
from typing import List


class GraphStatus(Enum):
    NOT_EXISTS = "not_exists"
    INCOMPLETE = "incomplete"
    OUTDATED = "outdated"
    READY = "ready"


class KnowledgeGraphPort(ABC):

    @abstractmethod
    def get_graph_status(self) -> GraphStatus:
        """Return the current status of the knowledge graph."""
        pass

    @abstractmethod
    async def build_from_docs(self, *, documents: List[str]) -> None:
        """Build the knowledge graph from the provided documents."""
        pass

    @abstractmethod
    async def build_from_source(self) -> None:
        """Build the knowledge graph from documents from the source dir."""
        pass
