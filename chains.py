import datetime
from dotenv import load_dotenv
from langchain_core.output_parsers.openai_tools import JsonOutputToolsParser, PydanticToolsParser
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from schemas import AnswerQuestion, ReviseAnswer


load_dotenv()


actor_prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            you are an expert reasercher current time: {time}
            1. {first_instruction}
            2. Reflect and critique your answer. Be severe to maximise improvement.
            3. Recommend earch queries to research information and improve your answer.

            """
         ),
         MessagesPlaceholder(variable_name="Messages"),
         ("system", "Answer the user's question above using the required format"),

    ]
).partial(
    time = lambda:datetime.datetime.now().isoformat(),
)



llm = ChatOpenAI(model="gpt-5-nano")
parser = JsonOutputToolsParser(return_id=True)
parser_pydentic = PydanticToolsParser(tools=[AnswerQuestion])




first_responder_prompt_template = actor_prompt_template.partial(first_instruction= "provide a detailed ~250 word answer")
first_responder_chain = first_responder_prompt_template | llm.bind_tools(tools=[AnswerQuestion],tool_choice="AnswerQuestion")

revise_instructions = """
Revise your previous answer using the new information.
- You should use the previous critique to add important information to your answer.
- You MUST include numerical citations in your revised answer to ensure it can be verified.
- Add a "References" section to the bottom of your answer (which does not count towards the word limit). In form of:
- [1] https://example.com
- [2] https://example.com
- You should use the previous critique to remove superfluous information from your answer and make SURE it is not more than 250 words.
 """


revisor_chain = actor_prompt_template.partial(first_instruction= revise_instructions) | llm.bind_tools(tools=[ReviseAnswer],tool_choice="ReviseAnswer")

def first_responder(state):
    """First responder node that processes the initial question."""
    messages = state["messages"]
    # Ensure the first message is a HumanMessage if it's a string
    if messages and isinstance(messages[0], str):
        messages = [HumanMessage(content=messages[0])]
    
    result = first_responder_chain.invoke({"Messages": messages})
    # Ensure the result is a BaseMessage before appending
    if not isinstance(result, BaseMessage):
        # Assuming result is a dict with 'tool_calls' as in tool_executor.py
        if isinstance(result, dict) and 'tool_calls' in result:
            result = AIMessage(content="", tool_calls=result['tool_calls'])
        else:
            # Fallback for unexpected format
            result = AIMessage(content=str(result))

    state["messages"] = messages + [result]
    return state

def revisor(state):
    """Revisor node that revises the answer based on search results."""
    messages = state["messages"]
    
    # Add tool_output as a SystemMessage or ToolMessage if available from the previous step
    # This part is crucial for passing search results to the revisor
    if state.get("tool_output"):
        messages.append(AIMessage(content="Tool Output:", tool_calls=state["tool_output"]))

    result = revisor_chain.invoke({"Messages": messages})

    # Ensure the result is a BaseMessage before appending
    if not isinstance(result, BaseMessage):
        if isinstance(result, dict) and 'tool_calls' in result:
            result = AIMessage(content="", tool_calls=result['tool_calls'])
        else:
            result = AIMessage(content=str(result))

    state["messages"] = messages + [result]
    return state


if __name__ == "__main__":
    human_message = HumanMessage(content= """
                write about AI-powered SOC / autonamous soc problem domain,
                A list of startups that do that and have raised capital
            """)
    
    chain = (first_responder_prompt_template | llm.bind_tools(tools=[AnswerQuestion], tool_choice="AnswerQuestion") | parser_pydentic)

    res = chain.invoke({"Messages": [human_message]})
    print(res)
