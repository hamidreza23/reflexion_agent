from dotenv import load_dotenv
from langchain_tavily import TavilySearch
from langchain_core.tools import StructuredTool
from langgraph.prebuilt import ToolNode
from schemas import AnswerQuestion, ReviseAnswer
from langchain_core.messages import BaseMessage, AIMessage

load_dotenv()

tavily_tool = TavilySearch(max_results=5)


def run_queries(search_queries: list[str], **kwargs):
    """ run the generated queries."""
    return tavily_tool.batch([{"query": query} for query in search_queries])

def execute_tool(state):
    """Execute tools based on the current state."""
    messages = state["messages"]
    
    # Use ToolNode to execute the tools
    tool_node = ToolNode(
        [
            StructuredTool.from_function(func=run_queries, name=AnswerQuestion.__name__),
            StructuredTool.from_function(func=run_queries, name=ReviseAnswer.__name__),
        ]
    )
    
    tool_output = tool_node.invoke(messages)
    
    # ToolNode.invoke returns a list of BaseMessage (ToolMessage) if successful
    # We need to append these messages directly to the state["messages"]
    if isinstance(tool_output, list) and all(isinstance(item, BaseMessage) for item in tool_output):
        state["messages"].extend(tool_output)
    elif isinstance(tool_output, BaseMessage):
        state["messages"].append(tool_output)
    else:
        # Handle unexpected output from ToolNode if necessary, e.g., convert to AIMessage
        state["messages"].append(AIMessage(content=str(tool_output)))
    
    return state







