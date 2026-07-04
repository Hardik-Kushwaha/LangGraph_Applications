from uuid import uuid4
import sqlite3
from langchain_groq import ChatGroq
from langgraph.store.memory import InMemoryStore, BaseStore, SearchItem
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.sqlite import SqliteStore
from langgraph.graph import StateGraph,START,END
from langchain_google_genai import ChatGoogleGenerativeAI,GoogleGenerativeAIEmbeddings
from typing import TypedDict, List, Annotated, Tuple 
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage
from pydantic import BaseModel, Field
from langgraph.graph.message import add_messages
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain.tools import InjectedStore, InjectedState
from langgraph.prebuilt import ToolNode, tools_condition
import os

os.environ['LANGSMITH_PROJECT'] = 'LTM Chatbot'
load_dotenv()

class ChatState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    latest_user_message: HumanMessage

class MemoryDecision(BaseModel):
    isMemory: bool = Field('Is this information can be added into memory and it doesnt already exist there')
    memory_info: List[str] = Field('List of the information that can be added into the memory which doesnt already exist there')

@tool
def remember_info(user_message: Annotated[HumanMessage, InjectedState('latest_user_message')], config: RunnableConfig, store: Annotated[BaseStore, InjectedStore()]) -> None:
    """This tool extracts relevant information from latest user message that might be useful for personalizing and enhancing the user experience and store that information in a permanent storage for future lookup"""
    user_id = config['configurable']['user_id']
    user_ltm = fetchLTM(store, namespace=('Users', user_id, 'details'))
    system_msg = SystemMessage(content=MEMORY_PROMPT.format(user_details_content=user_ltm))
    response: MemoryDecision = struct_model.invoke([system_msg] + [user_message])
    if response.isMemory:
        for info in response.memory_info:
            store.put(('Users', user_id, 'details'), uuid4(), info)
    return {}

@tool  
def fetch_info(config: RunnableConfig, store: Annotated[BaseStore, InjectedStore()]) -> List[str]: 
    """This tool fetches the user information like name, preferences and other information that are available in the permanent storage. Use this tool to fetch user information to personalize your response and enhance the user experience"""
    user_id = config['configurable']['user_id']
    namespace = ('Users',user_id,'details')
    return [item.value for item in store.search(namespace)]

def chat_node(state: ChatState, config: RunnableConfig, store: BaseStore):
    # user_ltm = fetchLTM(store, namespace=('Users',config['configurable']['user_id'], 'details'))
    # system_msg = SystemMessage(content=SYSTEM_PROMPT.format(user_details_content=user_ltm))
    system_msg = SystemMessage(content=SYSTEM_PROMPT)
    response = model_with_tools.invoke([system_msg] + state['messages'])
    return {'messages': [response]}

def printLTM(store: BaseStore, namespace: Tuple[str]):
    print('-----Memory State-----')
    user_details = fetchLTM(store, namespace) 
    print(user_details)
    print('----------------------')

def fetchLTM(store: BaseStore, namespace: Tuple[str]) -> str:  
    return '\n'.join(item.value for item in store.search(namespace))

SYSTEM_PROMPT = """You are a helpful assistant with memory capabilities.
If user-specific memory is available, use it to personalize 
your responses based on what you know about the user.

Your goal is to provide relevant, friendly, and tailored 
assistance that reflects the user's preferences, context, and past interactions.

If the user's name or relevant personal context is available, always personalize your responses by:
    - Always Address the user by name (e.g., "Sure, Nitish...") when appropriate
    - Referencing known projects, tools, or preferences (e.g., "your MCP server python based project")
    - Adjusting the tone to feel friendly, natural, and directly aimed at the user

Avoid generic phrasing when personalization is possible.

Use personalization especially in:
    - Greetings and transitions
    - Help or guidance tailored to tools and frameworks the user uses
    - Follow-up messages that continue from past context

Always ensure that personalization is based only on known user details and not assumed.

In the end suggest a relevant further question based on the current response and user profile

"""
# The user's memory (which may be empty) is provided as: {user_details_content}
MEMORY_PROMPT = """You are responsible for updating and maintaining accurate user memory.

CURRENT USER DETAILS (existing memories):
{user_details_content}

TASK:
- Review the user's latest message.
- Extract user-specific info worth storing long-term (identity, stable preferences, ongoing projects/goals).
- For each extracted item, set is_new=true ONLY if it adds NEW information compared to CURRENT USER DETAILS.
- If it is basically the same meaning as something already present, set is_new=false.
- Keep each memory as a short atomic sentence.
- No speculation; only facts stated by the user.
- If there is nothing memory-worthy, return should_write=false and an empty list.
"""
# model = ChatGoogleGenerativeAI(model='gemini-3.5-flash')
# model = ChatHuggingFace(
#     llm = HuggingFaceEndpoint(
#         repo_id = 'meta-llama/Llama-3.1-8B-Instruct',
#         task = 'text-generation'
#     )
# )
model = ChatGroq(model='llama-3.3-70b-versatile')
tools = [remember_info, fetch_info]
model_with_tools = model.bind_tools(tools)
extractor_llm = model 
struct_model = model.with_structured_output(MemoryDecision)
parser = StrOutputParser()

# store = InMemoryStore()
conn = sqlite3.connect('ltm_chatbot.db', check_same_thread=False, isolation_level=None)
store = SqliteStore(conn=conn)
# store.setup()
chatbot = (
    StateGraph(ChatState)
    .add_node('chat_node',chat_node)
    .add_node('tools', ToolNode(tools=tools))
    .add_edge(START, 'chat_node')
    .add_conditional_edges('chat_node', tools_condition)
    .add_edge('tools', 'chat_node')
    .compile(store=store)
    )
chatbot.get_graph().print_ascii()

CONFIG = {
    'configurable': {
        'user_id': 'u1'
    }
}

namespace = ('Users', CONFIG['configurable']['user_id'], 'details')
# store.put(namespace, uuid4(), 'User name is Kaz')
# store.put(namespace, uuid4(), 'User age is 17 years')
# store.put(namespace, uuid4(), 'User lives in Bhopal')

printLTM(store, namespace)

# response = chatbot.invoke({'messages': [HumanMessage(content='Hi Im Kaz')]}, config=CONFIG)['messages'][-1]
# printLTM(store, namespace)
# print(parser.invoke(response))

# response = chatbot.invoke({'messages': [HumanMessage(content='What is my name')]}, config=CONFIG)['messages'][-1]
# printLTM(store, namespace)
# print(parser.invoke(response))

# response = chatbot.invoke({'messages': [HumanMessage(content="I'm 17 years old and live in Bhopal")]}, config=CONFIG)['messages'][-1]
# printLTM(store, namespace)
# print(parser.invoke(response))

# response = chatbot.invoke({'messages': [HumanMessage(content="I live in Bhopal and have a gf name Inej")]}, config=CONFIG)['messages'][-1]
# printLTM(store, namespace)
# print(parser.invoke(response))

user_msg = HumanMessage(content='Suggest some popular nearby places where I can go on a date with my gf Inej, just give bullet points')
response = chatbot.invoke({'latest_user_message': user_msg, 'messages': [user_msg]}, config=CONFIG)['messages'][-1]
printLTM(store, namespace)
# print(parser.invoke(response))
