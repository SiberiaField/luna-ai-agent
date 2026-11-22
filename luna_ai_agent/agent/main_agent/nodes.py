from langchain.messages import SystemMessage
from langgraph.runtime import Runtime

from luna_ai_agent.agent.main_agent.state import AgentState, AgentContext


async def llm_call(state: AgentState, runtime: Runtime[AgentContext]):
    return {
        "messages": [
            await runtime.context["llm"].ainvoke(
                [
                    SystemMessage(
                        content=runtime.context["system_prompt"]
                    )
                ]
                + state["messages"]
            )
        ]
    }
