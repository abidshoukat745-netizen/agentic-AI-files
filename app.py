from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from typing import Annotated, TypedDict
from dotenv import load_dotenv

load_dotenv()

# --- Tools ---
@tool
def get_weather(city: str) -> str:
    """Get the current weather for a given city."""
    return f"It's always sunny in {city}, 25°C."

@tool
def add_numbers(a: float, b: float) -> str:
    """Add two numbers together."""
    return f"The sum of {a} and {b} is {a + b}."

tools = [get_weather, add_numbers]
tools_by_name = {t.name: t for t in tools}

# --- State ---
class State(TypedDict):
    messages: Annotated[list, add_messages]

# --- LLM bound to tools ---
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
llm_with_tools = llm.bind_tools(tools)

# --- Nodes ---
def call_llm(state: State):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

def call_tool(state: State):
    last_message = state["messages"][-1]
    results = []
    for tool_call in last_message.tool_calls:
        selected_tool = tools_by_name[tool_call["name"]]
        output = selected_tool.invoke(tool_call["args"])
        results.append(ToolMessage(content=output, tool_call_id=tool_call["id"]))
    return {"messages": results}

# --- Conditional edge: decide loop or stop ---
def should_continue(state: State):
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    return END

# --- Build the graph ---
graph = StateGraph(State)
graph.add_node("llm", call_llm)
graph.add_node("tools", call_tool)

graph.add_edge(START, "llm")
graph.add_conditional_edges("llm", should_continue)
graph.add_edge("tools", "llm")  # loop back after tool runs

app = graph.compile()

# --- Run it ---
result = app.invoke({"messages": [HumanMessage(content="What's the weather in Lahore, and what's 5 + 7?")]})
print(result["messages"][-1].content)