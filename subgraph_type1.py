from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import os 

load_dotenv()
os.environ['LANGSMITH_PROJECT'] = 'Subgraph Type 1'

class State(TypedDict):
    topic: str 
    blog: str

class BlogState(TypedDict):
    topic: str 
    length: str 
    tone: str 
    blog: str

def create_blog(state: State) -> dict:
    sub_state = subgraph.invoke({'topic': state['topic'], 'length': 'short (less than 100 words)', 'tone': 'humor'})
    return {'blog': sub_state['blog']}

def generate_blog(state: BlogState) -> dict: 
    prompt = f"Write a blog on the topic {state['topic']} of length {state['length']} in {state['tone']} tonality"
    blog = model.invoke(prompt).content
    return {'blog': blog}

graph = StateGraph(State)
graph.add_node('create_blog', create_blog)
graph.add_edge(START, 'create_blog')
graph.add_edge('create_blog',END)

subgraph = (
    StateGraph(BlogState)
    .add_node('generate_blog',generate_blog)
    .add_edge(START, 'generate_blog')
    .add_edge('generate_blog', END)
    .compile()
    )

workflow = graph.compile()
model = ChatGoogleGenerativeAI(model='gemini-3.1-pro-preview')
model = ChatHuggingFace(
    llm = HuggingFaceEndpoint(
        repo_id='meta-llama/Llama-3.3-70B-Instruct',
        task='text-generation'
    )
)
result = workflow.invoke({'topic':'Black Hole'})
print(result['blog'])