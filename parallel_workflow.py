from langgraph.graph import StateGraph,START,END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel,Field
from typing import Annotated,TypedDict
import operator
from dotenv import load_dotenv

load_dotenv()

class OutputSchema(BaseModel):
    feedback: str = Field(description='Give a feeback on the essay')
    score: int = Field(description='Score based on feedback',ge=0, le=10)

class StateSchema(BaseModel):
    essay: str
    language_feedback: str = ''
    factual_feedback: str = ''
    clarity_feedback: str = ''
    individual_scores: Annotated[list[int], operator.add] = Field(default_factory=list)
    overall_feedback: str = ''
    overall_score: float = 0 

def langAnalysis(state: StateSchema) -> dict:
    prompt = f"Analyze the following essay and give the feedback on the basis of language only \n{state.essay}"
    output = struct_model.invoke(prompt)
    return {'language_feedback': output.feedback, 'individual_scores': [output.score]}

def factualAnalysis(state: StateSchema) -> dict: 
    prompt = f"Analyze the following essay and give the feedback on the basis of facts only \n{state.essay}"
    output = struct_model.invoke(prompt)
    return {'factual_feedback': output.feedback, 'individual_scores': [output.score]}

def clarityAnalysis(state: StateSchema) -> dict: 
    prompt = f"Analyze the following essay and give the feedback on the basis of clarity only \n{state.essay}"
    output = struct_model.invoke(prompt)
    return {'clarity_feedback': output.feedback, 'individual_scores': [output.score]}

def overallAnalysis(state: StateSchema) -> dict: 
    prompt = f"Analyze the following essay and give the overall feedback \n{state.essay}"
    output = model.invoke(prompt)
    return {'overall_feedback': output.content, 'overall_score': round(sum(state.individual_scores)/len(state.individual_scores),2)}

model = ChatGoogleGenerativeAI(model='gemini-2.5-flash')
struct_model = model.with_structured_output(OutputSchema)
parser = StrOutputParser()


graph = StateGraph(StateSchema)

graph.add_node('language_analysis', langAnalysis)
graph.add_node('factual_analysis', factualAnalysis)
graph.add_node('clarity_analysis', clarityAnalysis)
graph.add_node('overall_analysis', overallAnalysis)

graph.add_edge(START,'language_analysis')
graph.add_edge(START,'factual_analysis')
graph.add_edge(START,'clarity_analysis')

graph.add_edge('language_analysis','overall_analysis')
graph.add_edge('factual_analysis','overall_analysis')
graph.add_edge('clarity_analysis','overall_analysis')

graph.add_edge('overall_analysis', END)

workflow = graph.compile()
workflow.get_graph().print_ascii()
essay = '''
In Eastern Europe, the fallout from prolonged territorial conflicts continues to destabilise continental security. The institutional rift between Russia and Western nations has created a permanent state of high military alert along NATO's eastern flank. European nations have drastically overhauled their defense policies, investing heavily in domestic military capabilities and energy independence. This ongoing confrontation has solidified a deep geopolitical divide, effectively ending decades of post-Cold War security architecture. The economic consequences remain widespread, driving regional inflation, altering global agricultural trade, and forcing a complete restructuring of global energy supply lines away from previous dependencies.
The Middle East remains a highly volatile focal point, where regional power struggles frequently intersect with global interests. Strategic shipping lanes, such as the Red Sea and the Strait of Hormuz, face constant disruptions from state and non-state actors, directly impacting global trade and shipping costs. The delicate balance of power is constantly tested by shifting alliances, civil unrest, and proxy conflicts. Major global powers find themselves drawn into these dynamics to protect economic interests and maritime security, making the region a persistent source of unpredictable global shocks.
Compounding these regional flashpoints is the weaponisation of critical technologies and resource supply chains. Geopolitical tension is no longer confined to military maneuvers; it is actively fought through semiconductor export controls, cyber warfare, and the race to secure critical minerals required for the green energy transition. Governments are moving away from traditional globalization toward economic decoupling and near-shoring to protect national infrastructure. This fragmentation of the global economy creates new vulnerabilities, as nations prioritize security over economic efficiency, leading to a more polarized and less cooperative international order.
'''
initial_state = {'essay': essay}
final_state = workflow.invoke(initial_state)
print(final_state['language_feedback'])
print(final_state['clarity_feedback'])
print(final_state['factual_feedback'])
print(final_state['overall_feedback'])
print(final_state['individual_scores'])
print(final_state['overall_score'])