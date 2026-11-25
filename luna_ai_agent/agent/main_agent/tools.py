from langchain.tools import tool, ToolRuntime

from luna_ai_agent.agent.main_agent.state import AgentContext


@tool
async def search_knowledge(runtime: ToolRuntime[AgentContext], query: str) -> str:
    """Search for information relevant to the query using the internal knowledge graph"""
    return await runtime.context["retriever"].local_search(query=query)
