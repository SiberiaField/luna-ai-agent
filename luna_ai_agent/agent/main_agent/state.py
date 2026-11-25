from typing import TypedDict, Annotated
import operator

from langchain.chat_models import BaseChatModel
from langchain.messages import AnyMessage

from luna_ai_agent.rag.retriever import Retriever


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]


class AgentContext(TypedDict):
    llm: BaseChatModel
    system_prompt: str
    retriever: Retriever
    user_id: str
    session_id: str
