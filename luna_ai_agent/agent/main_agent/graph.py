from langgraph.graph import StateGraph, START
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from luna_ai_agent.agent.main_agent.state import AgentState, AgentContext
from luna_ai_agent.agent.main_agent.nodes import llm_call
from luna_ai_agent.agent.main_agent.tools import search_knowledge


def build_graph() -> CompiledStateGraph:
    builder = StateGraph(AgentState, context_schema=AgentContext)
    builder.add_node("llm", llm_call)
    builder.add_node("tools", ToolNode([search_knowledge]))

    builder.add_edge(START, "llm")
    builder.add_conditional_edges(
        "llm",
        tools_condition
    )
    builder.add_edge("tools", "llm")

    return builder.compile()
