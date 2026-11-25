from typing import override

from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph
from langchain.chat_models import BaseChatModel

from luna_ai_agent.application.ports.agent import AgentPort
from luna_ai_agent.application.dto.messages import ChatInput
from luna_ai_agent.rag.retriever import Retriever


class MainAgent(AgentPort):
    def __init__(
        self,
        graph: CompiledStateGraph,
        llm: BaseChatModel,
        system_prompt: str,
        internal_knowledge_retriever: Retriever
    ) -> None:
        super().__init__()
        self._graph = graph
        self._llm = llm
        self._system_prompt = system_prompt
        self._internal_knowledge_retriever = internal_knowledge_retriever

    @override
    async def ainvoke(
        self,
        *,
        input: ChatInput,
    ) -> str:
        result = await self._graph.ainvoke(
            {
                "messages": [
                    HumanMessage(content=input["content"])
                ]
            },
            context={
                "llm": self._llm,
                "system_prompt": self._system_prompt,
                "retriever": self._internal_knowledge_retriever,
                "user_id": input["user_id"],
                "session_id": input["session_id"]
            }
        )

        return result["messages"][-1].content
