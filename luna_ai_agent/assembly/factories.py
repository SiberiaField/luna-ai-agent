from luna_ai_agent.core.config import Settings
from luna_ai_agent.llm.ollama_chat import create_chat_model
from luna_ai_agent.agent.graph import build_graph
from luna_ai_agent.agent.runtime import LangGraphAgent
from luna_ai_agent.agent.utils.load_prompt import load_prompt


def build_agent(settings: Settings) -> LangGraphAgent:
    system_prompt = load_prompt("system_prompt")
    llm = create_chat_model(settings.ollama)
    compiled_graph = build_graph()
    return LangGraphAgent(compiled_graph, llm, system_prompt)
