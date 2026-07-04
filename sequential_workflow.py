from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from typing import TypedDict
from dotenv import load_dotenv

load_dotenv()

class LLMState(TypedDict):
    user_query: str 
    outline: str 
    article: str 
    evaluation_score: int 

# model = ChatGoogleGenerativeAI(model='gemini-3.5-flash')
llm = HuggingFaceEndpoint(
    repo_id = 'meta-llama/Llama-3.1-8B-Instruct',
    task = 'text-generation'
)
model = ChatHuggingFace(llm=llm)
parser = StrOutputParser()

def createOutline(state: LLMState) -> LLMState:
    prompt = PromptTemplate(
        template = 'Create an outline for an article on the {topic} which includes diverse perspectives',
        input_variables= ['topic']
    )
    chain = prompt | model | parser
    state['outline'] = chain.invoke({'topic': state['user_query']})
    return state

def generateArticle(state: LLMState) -> LLMState:
    prompt = PromptTemplate(
        template='Write an article based on the following outline\nOutline: {outline}',
        partial_variables = {'outline': state['outline']}
    )
    chain = prompt | model | parser
    state['article'] = chain.invoke({})
    return state

def evaluate(state: LLMState) -> LLMState:
    prompt = PromptTemplate(
        template='Evaluate the following article based on the provided outline and give an evaluation score an integer between 0 to 10\nArticle: {article} \n\nOutline: {outline}',
        partial_variables = {'article': state['article'], 'outline': state['outline']}
    )
    chain = prompt | model | parser
    state['evaluation_score'] = chain.invoke({})
    return state

graph = StateGraph(LLMState)

graph.add_node('outline', createOutline)
graph.add_node('generateArticle', generateArticle)
graph.add_node('evaluate', evaluate)

graph.add_edge(START, 'outline')
graph.add_edge('outline', 'generateArticle')
graph.add_edge('generateArticle', 'evaluate')
graph.add_edge('evaluate', END)

workflow = graph.compile()

initial_state = {'user_query': 'Karna from Mahabharat'}
final_state = workflow.invoke(initial_state)

print(final_state['user_query'],end='\n\n')
print(final_state['outline'],end='\n\n')
print(final_state['article'],end='\n\n')
print(final_state['evaluation_score'])
