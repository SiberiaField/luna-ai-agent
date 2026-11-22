from luna_ai_agent.core.config import Settings
from luna_ai_agent.agent.runtime import LangGraphAgent
from luna_ai_agent.agent.utils.load_prompt import load_prompt
from luna_ai_agent.agent.llm import create_chat_model

from luna_ai_agent.agent.main_agent.graph import build_graph


def build_main_agent(settings: Settings) -> LangGraphAgent:
    system_prompt = load_prompt("main_agent", "system_prompt")
    llm = create_chat_model(settings.main_agent_llm)
    compiled_graph = build_graph()
    return LangGraphAgent(compiled_graph, llm, system_prompt)
