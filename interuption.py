from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command
from typing import Annotated, TypedDict
from dotenv import load_dotenv

load_dotenv()

@tool
def delete_record(record_id: str) -> str:
    """Delete a record by its ID. This is a destructive action requiring approval."""
    # This pauses the ENTIRE graph and surfaces a request for human approval
    decision = interrupt({
        "action": "delete_record",
        "record_id": record_id,
        "question": f"Approve deletion of record '{record_id}'? (yes/no)"
    })

    if decision == "yes":
        return f"Record '{record_id}' was deleted."
    else:
        return f"Deletion of '{record_id}' was REJECTED by human reviewer. Action not taken."

@tool
def get_record(record_id: str) -> str:
    """Look up a record by ID (safe, read-only, no approval needed)."""
    return f"Record '{record_id}': status=active, owner=Abid."

tools = [delete_record, get_record]
tools_by_name = {t.name: t for t in tools}

class State(TypedDict):
    messages: Annotated[list, add_messages]

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
llm_with_tools = llm.bind_tools(tools)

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

def should_continue(state: State):
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    return END

graph = StateGraph(State)
graph.add_node("llm", call_llm)
graph.add_node("tools", call_tool)

graph.add_edge(START, "llm")
graph.add_conditional_edges("llm", should_continue)
graph.add_edge("tools", "llm")

checkpointer = InMemorySaver()
app = graph.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "session-1"}}

result = app.invoke(
    {"messages": [HumanMessage(content="Delete record ID 4521")]},
    config
)

print(result["messages"][-1].content)
print(result["__interrupt__"])