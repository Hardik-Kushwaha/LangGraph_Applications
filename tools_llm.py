from langgraph.graph import StateGraph,START,END
from langgraph.prebuilt import tools_condition, ToolNode
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage,BaseMessage
from typing import TypedDict, Annotated, List
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
import os
os.environ['LANGCHAIN_PROJECT'] = 'Demo tools'

load_dotenv()
    
@tool
def calculator(first_num: float, second_num: float, operation: str) -> str:
    '''Performs the given operation addition, multiplication, subtraction or division on the first number and second number'''
    a,b = first_num,second_num 
    if operation == 'addition': return str(a+b)
    elif operation == 'subtraction': return str(a-b)
    elif operation == 'multiplication': return str(a*b)
    elif operation == 'division':
        if b == 0: return 'Denominator cant be zero'
        return str(a/b)
    else: return 'Invalid Operation'


model = ChatGoogleGenerativeAI(model='gemini-2.5-flash')
tools = [DuckDuckGoSearchRun(), calculator]
# tools = [calculator]
model_with_tools = model.bind_tools(tools)

class StateSchema(TypedDict):
    messages: Annotated[List[str], add_messages]

def chatNode(state: StateSchema) -> dict:
    response = model_with_tools.invoke(state['messages'])
    return {'messages': [response]}


graph = StateGraph(StateSchema)

graph.add_node('chat_node',chatNode)
tool_node = ToolNode(tools)
graph.add_node('tools', tool_node)

graph.add_edge(START,'chat_node')
graph.add_conditional_edges('chat_node', tools_condition)
graph.add_edge('tools', 'chat_node')

chatbot = graph.compile()
chatbot.get_graph().print_ascii()

final_state = chatbot.invoke({'messages': HumanMessage('Whats the number of views of Indias got Latent S2 E1 on Youtube, divide the number of views by 100')})
print(final_state['messages'][-1].content)