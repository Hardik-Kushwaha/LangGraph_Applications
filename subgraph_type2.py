from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import os 

load_dotenv()
os.environ['LANGSMITH_PROJECT'] = 'Subgraph Type 2'

class State(TypedDict):
    topic: str 
    blog: str
    length: str 
    tone: str 

def generate_blog(state: State) -> dict: 
    prompt = f"Write a blog on the topic {state['topic']} of length {state['length']} in {state['tone']} tonality"
    blog = model.invoke(prompt).content
    return {'blog': blog}

subgraph = (
    StateGraph(State)
    .add_node('generate_blog',generate_blog)
    .add_edge(START, 'generate_blog')
    .add_edge('generate_blog', END)
    .compile()
    )
graph = StateGraph(State)
graph.add_node('create_blog', subgraph)
graph.add_edge(START, 'create_blog')
graph.add_edge('create_blog',END)


workflow = graph.compile()
workflow.get_graph().print_ascii()

model = ChatGoogleGenerativeAI(model='gemini-3.1-pro-preview')
model = ChatHuggingFace(
    llm = HuggingFaceEndpoint(
        repo_id='meta-llama/Llama-3.3-70B-Instruct',
        task='text-generation'
    )
)

result = workflow.invoke({'topic':'Human Physology', 'length': 'short (less than 100 words', 'tone': 'humor'})
print(result['blog'])