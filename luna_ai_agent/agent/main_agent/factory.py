from luna_ai_agent.core.config.settings import Settings
from luna_ai_agent.agent.main_agent.runtime import MainAgent
from luna_ai_agent.agent.utils.load_prompt import load_prompt
from luna_ai_agent.agent.llm import create_chat_model
from luna_ai_agent.rag.retriever import Retriever

from luna_ai_agent.agent.main_agent.graph import build_graph


def build_main_agent(settings: Settings, internal_knowledge_retriever: Retriever) -> MainAgent:
    llm = create_chat_model(settings.main_agent_llm)
    system_prompt = load_prompt("main_agent", "system_prompt")
    compiled_graph = build_graph()
    return MainAgent(compiled_graph, llm, system_prompt, internal_knowledge_retriever)
