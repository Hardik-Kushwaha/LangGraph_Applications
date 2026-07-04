from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from langchain_community.tools import DuckDuckGoSearchResults, DuckDuckGoSearchRun
from dotenv import load_dotenv
from langgraph.graph import StateGraph,START,END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import ToolNode, tools_condition
import sqlite3
from typing import TypedDict, Annotated, List
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph.message import add_messages
from langchain_core.tools import tool
import os 
os.environ['LANGCHAIN_PROJECT'] = 'ChatBot Project'

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id = 'meta-llama/Llama-3.3-70B-Instruct',
    task = 'text-generation'
)

model = ChatGoogleGenerativeAI(model='gemini-2.5-flash')
# model = ChatHuggingFace(llm = llm)

@tool
def multiply(first_num: float, second_num: float) -> float:
    '''Multiply given two numbers'''
    return first_num*second_num

tools = [DuckDuckGoSearchRun(), multiply]
model_with_tools = model.bind_tools(tools)

class ChatState(TypedDict):
    message_history: Annotated[List[BaseMessage], add_messages]

def chat_node(state: ChatState) -> dict: 
    response = model_with_tools.invoke(state['message_history'])
    return {'message_history': [response]} 

def router(state: ChatState):
    message = state['message_history'][-1]
    if isinstance(message, AIMessage) and message.tool_calls: return 'tools_node'
    return '__end__'

graph = StateGraph(ChatState)

graph.add_node('chat_node', chat_node)
graph.add_node('tools_node',ToolNode(tools=tools, messages_key='message_history'))
graph.add_edge(START, 'chat_node')
graph.add_conditional_edges('chat_node',router)
graph.add_edge('tools_node','chat_node')

conn = sqlite3.connect('chatbot.db', check_same_thread=False)
checkpointer = SqliteSaver(conn)
chatbot = graph.compile(checkpointer=checkpointer)
# chatbot.get_graph().print_ascii()

# while True: 
#     user_query = input('User: ' )
#     CONFIG = {'configurable': {'thread_id': 'thread-1'}}
#     final_state = chatbot.invoke({'message_history': [HumanMessage(content=user_query)]}, config=CONFIG)
#     reply = final_state['message_history'][-1].content
#     print('ChatBot: ',reply)
#     if user_query.strip() in ['exit' , 'quit', 'bye']: break 

def getThreads():
    threads = set()
    for ck in checkpointer.list(None): threads.add(ck.config['configurable']['thread_id'])
    return list(threads) 
