from langgraph.prebuilt import tools_condition, ToolNode
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated, List 
from langchain_core.tools import tool
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os 

load_dotenv() 
os.environ['LANGCHAIN_PROJECT'] = 'HITL'

class StateSchema(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]

def chat_node(state: StateSchema) -> dict:
    response = llm_with_tools.invoke(state['messages'])
    return {'messages': [response]}

@tool 
def buy_stocks(symbol: str, quantity: float) -> str:
    '''This tool uses the api to connect to stock market application and buys the specified quantity of stocks with the given symbol'''
    decision = interrupt('Do you want to buy yes/no ??\n')
    if decision == 'yes': return 'Transaction completed'
    return 'Transaction declined by human'

model = ChatHuggingFace(
    llm = HuggingFaceEndpoint(
        repo_id = 'meta-llama/Llama-3.3-70B-Instruct',
        task = 'text-generation'
    )
)
# model = ChatGoogleGenerativeAI(model='gemini-3.5-flash')
tools = [buy_stocks]
llm_with_tools = model.bind_tools(tools=tools)

graph = StateGraph(StateSchema)

graph.add_node('chat',chat_node)
graph.add_node('tools',ToolNode(tools=tools))

graph.add_edge(START, 'chat')
graph.add_conditional_edges('chat',tools_condition)
graph.add_edge('tools','chat')

chatbot = graph.compile(checkpointer=InMemorySaver())

CONFIG = {
    'configurable': {
        'thread_id': 'thread-1'
    }
}
while True:
    query = input('User: ')
    if query in ['exit', 'quit']: break
    response = chatbot.invoke({'messages': [HumanMessage(content=query)]}, config = CONFIG)

    interrupts = response.get('__interrupt__',[])
    for interrupt_obj in interrupts:
        user_input = input(interrupt_obj.value)
        response = chatbot.invoke(Command(resume=user_input), config = CONFIG)
        # response = chatbot.stream(Command(resume=user_input), config = CONFIG, stream_mode='messages')
        # for msg_chunk,metadata in response: 
        #     if msg_chunk.content: print(msg_chunk.content,end='',flush=True)

    print('AI: ',response['messages'][-1].content)