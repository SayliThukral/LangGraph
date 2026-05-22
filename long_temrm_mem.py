# ========================= OPENAI CHATGPT + LANGGRAPH LONG TERM MEMORY =========================

from typing import Annotated
from typing_extensions import TypedDict
from dotenv import load_dotenv
import os

from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

from langchain_openai import ChatOpenAI

# ========================= OPENAI LLM =========================

llm = ChatOpenAI(
    model="gpt-4o-mini",   # you can also use gpt-4.1, gpt-4o etc
    temperature=0.3,
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

# ========================= STATE =========================

class State(TypedDict):
    messages: Annotated[list, add_messages]

# ========================= MEMORY =========================

memory = MemorySaver()

# ========================= CHATBOT FUNCTION =========================

def chatbot(state: State):

    response = llm.invoke(state["messages"])

    return {
        "messages": [response]
    }

# ========================= GRAPH =========================

graph_builder = StateGraph(State)

graph_builder.add_node("chatbot", chatbot)

graph_builder.add_edge(START, "chatbot")

graph = graph_builder.compile(checkpointer=memory)

# ========================= CONFIG =========================

config = {
    "configurable": {
        "thread_id": "user_001"
    }
}

# ========================= CHAT LOOP =========================

while True:

    user_input = input("You: ")

    if user_input.lower() in ["exit", "quit"]:
        break

    response = graph.invoke(
        {
            "messages": [HumanMessage(content=user_input)]
        },
        config=config
    )

    print("Bot:", response["messages"][-1].content)