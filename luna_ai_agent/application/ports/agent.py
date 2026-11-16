from abc import abstractmethod, ABC

from luna_ai_agent.application.dto.messages import ChatInput


class AgentPort(ABC):
    @abstractmethod
    async def ainvoke(
        self,
        *,
        input: ChatInput
    ) -> str:
        raise NotImplementedError
