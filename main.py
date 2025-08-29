from dotenv import load_dotenv
from typing import List, TypedDict, Annotated

from langchain_core.messages import BaseMessage, ToolMessage
from langgraph.graph import END, StateGraph
from chains import revisor, first_responder
from tool_executor import execute_tool


load_dotenv()
MAX_ITERATIONS = 2

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], "The messages in the conversation"]

builder = StateGraph(AgentState)
builder.add_node("draft", first_responder)
builder.add_node("execute_tools", execute_tool)
builder.add_node("revise", revisor)
builder.add_edge("draft", "execute_tools")
builder.add_edge("execute_tools", "revise")

def event_loop(state: AgentState) -> str:
    messages = state["messages"]
    count_tool_visits = sum(isinstance(item, ToolMessage) for item in messages)
    num_iterations = count_tool_visits
    if num_iterations > MAX_ITERATIONS:
        return END
    return "execute_tools"

builder.add_conditional_edges("revise", event_loop)
builder.set_entry_point("draft")
app = builder.compile()
app.get_graph().draw_mermaid_png(output_file_path="flow.png")


if __name__ == "__main__":
    # Initialize state with the input message
    initial_state = {
        "messages": [
            'Write about AI-powered SOC / Autonomous SOC problem domain, list startups that do that and raise capital'
        ]
    }
    res = app.invoke(initial_state)
    print(res["messages"][-1].tool_calls[0]['args']['answer'])


