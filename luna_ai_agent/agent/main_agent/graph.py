from langgraph.graph import StateGraph, START
from langgraph.graph.state import CompiledStateGraph

from luna_ai_agent.agent.main_agent.state import AgentState, AgentContext
from luna_ai_agent.agent.main_agent.nodes import llm_call


def build_graph() -> CompiledStateGraph:
    graph = StateGraph(AgentState, context_schema=AgentContext)
    graph.add_node("llm_call", llm_call)

    graph.add_edge(START, "llm_call")

    return graph.compile()
