from typing import Annotated

from langchain_core.messages import BaseMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from agent.llm import get_llm
from agent.tools import get_tools


# ── State ────────────────────────────────────────────────────────────
# State is a shared dict passed between every node
# Every node reads from it and writes back to it
#
# add_messages is a special reducer — instead of replacing the messages
# list, it APPENDS new messages to it (this is our memory!)
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


llm = get_llm()
tools = get_tools()
llm_with_tools = llm.bind_tools(tools)
tool_map = {tool.name: tool for tool in tools}


def call_llm(state: AgentState) -> AgentState:
    print("\n[Node: call_llm]")
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


def run_tools(state: AgentState) -> AgentState:
    print("\n[Node: run_tools]")

    last_message = state["messages"][-1]
    tool_results = []

    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        print(f"  → Running: {tool_name} with {tool_args}")
        result = tool_map[tool_name].invoke(tool_args)
        print(f"  → Result: {str(result)[:100]}")

        tool_results.append(
            ToolMessage(content=str(result), tool_call_id=tool_call["id"])
        )

    return {"messages": tool_results}


def should_use_tools(state: AgentState) -> str:
    last_message = state["messages"][-1]

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        print("\n[Edge: LLM wants tools → routing to run_tools]")
        return "run_tools"

    print("\n[Edge: no tools needed → routing to END]")
    return END


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("call_llm", call_llm)
    graph.add_node("run_tools", run_tools)

    graph.add_edge(START, "call_llm")

    graph.add_conditional_edges("call_llm", should_use_tools)

    graph.add_edge("run_tools", "call_llm")

    return graph.compile()
