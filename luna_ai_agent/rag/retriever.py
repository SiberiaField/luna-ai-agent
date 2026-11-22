from abc import abstractmethod, ABC


class Retriever(ABC):
    @abstractmethod
    async def local_search(
        self,
        *,
        query: str
    ) -> str:
        raise NotImplementedError
