from luna_ai_agent.application.ports import AgentPort
from luna_ai_agent.application.dto.messages import ChatInput, ChatResult


class ChatUseCase:
    def __init__(
        self,
        agent: AgentPort,
    ) -> None:
        self._agent = agent

    async def execute(
        self,
        input: ChatInput,
    ) -> ChatResult:
        answer = await self._agent.ainvoke(
            message=input["content"],
            user_id=input["user_id"],
            session_id=input["session_id"],
        )

        return ChatResult(
            answer=answer,
            session_id=input["session_id"]
        )
