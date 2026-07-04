from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, RemoveMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from typing import TypedDict, List, Annotated
from dotenv import load_dotenv
import os

os.environ['LANGSMITH_PROJECT'] = 'Short Term Memory'
load_dotenv()

class ChatState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    summary: str 

def chat_node(state: ChatState) -> dict:
    messages = []
    if 'summary' in state: messages.append(SystemMessage(content=state['summary']))
    messages.extend(state['messages'])
    response = model.invoke(messages)
    return {'messages': [response]}

def summarize(state: ChatState) -> dict:
    deleted_msg = state['messages'][:-2]
    if 'summary' in state:
        prompt = f"Summarize the previous conversation history and the current chat conversation and generate a summary\n Previous chat summary: {state['summary']} \n Current chat conversation: {deleted_msg}"
    else: prompt = f"Summarize the chat conversation and generate a summary of it \n chat history: {deleted_msg}"
    summary = model.invoke(prompt).content
    deleted_msg = [RemoveMessage(id=msg.id) for msg in deleted_msg]
    return {'summary': summary, 'messages': deleted_msg}

def summarize_check(state: ChatState) -> bool: return len(state['messages']) > 6

model = ChatGoogleGenerativeAI(model='gemini-3.5-flash')
model = ChatHuggingFace(
    llm = HuggingFaceEndpoint(
        repo_id = 'meta-llama/Llama-3.3-70B-Instruct',
        task = 'text-generation'
    )
)
chatbot = (
    StateGraph(ChatState)
    .add_node('chat_node', chat_node)
    .add_node('summarize', summarize)
    .add_edge(START, 'chat_node')
    .add_conditional_edges('chat_node', summarize_check, {True: 'summarize', False: '__end__'})
    .add_edge('summarize', END)
    .compile(checkpointer=InMemorySaver())
)
CONFIG = {
    'configurable': {
        'thread_id': 'thread-1'
    }
}
chatbot.invoke({'messages': [HumanMessage(content='Hi my name is Kaz')]}, config=CONFIG)
chatbot.invoke({'messages': [HumanMessage(content='I love sushi')]}, config=CONFIG)
chatbot.invoke({'messages': [HumanMessage(content='I am 17 years old')]}, config=CONFIG)
chatbot.invoke({'messages': [HumanMessage(content='Inej is my gf')]}, config=CONFIG)
chatbot.invoke({'messages': [HumanMessage(content='What is my name')]}, config=CONFIG)