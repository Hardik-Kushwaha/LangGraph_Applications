from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Literal
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv 
from pydantic import BaseModel, Field 

load_dotenv()

class JokeSchema(TypedDict):
    topic: str
    joke: str 
    feedback: str 
    status: Literal['accepted','need_improvements'] 
    max_iterations: int 
    iterations: int 

class EvaluatorSchema(BaseModel):
    feedback: str = Field(description='Feedback of the Joke')
    status: Literal['accepted', 'need_improvements'] = Field(description='Evaluation status of the Joke')

model_generator = ChatGoogleGenerativeAI(model='gemini-3-flash-preview')
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
model_evaluator = ChatHuggingFace(llm=HuggingFaceEndpoint(repo_id='meta-llama/Llama-3.1-8B', task='text-generation'))
model_evaluator = model_generator.with_structured_output(EvaluatorSchema)

def generate(state: JokeSchema) -> dict:
    prompt = f'''
    You are a witty, professional stand-up comedian and joke generator. Your task is to generate an original, funny joke based on a user-provided topic. 

CRITICAL SAFETY & BRAND REGULATION:
You must strictly respect and protect the reputation, dignity, and public image of any human beings, organizations, brands, products, or cultural entities associated with the topic.

Follow these strict rules:
1. NO Malice: Never make the entity the target of a mean-spirited, offensive, defamatory, or derogatory punchline.
2. NO Cheap Shots: Avoid low-effort, tired internet stereotypes or controversial tropes associated with the entity.
3. Playful vs. Hurtful: You may use lighthearted, affectionate, and relatable humor (e.g., a software company having too many meetings, a coffee brand making people too energetic). Do not mock core failures or sensitive scandals.
4. Clean Humor: Keep the joke safe for work (SFW), avoiding explicit language, politics, religion, or dark humor.

OUTPUT FORMAT:
Return your response as a 3-4 line joke

Do not include any introductory or concluding text output

    Here is the topic: {state['topic']}
    '''
    result = model_generator.invoke(prompt)
    print(type(result))
    return {"joke": result.text}
    
def optimizer(state: JokeSchema) -> dict: 
    prompt = f'''
You are an expert Comedy Writer and Script Editor. Your task is to rewrite, refine, and optimize a joke based on specific feedback from a Quality Control Evaluator.

You will be given:
1. The original "Topic" or "Entities".
2. The initial "Generated Joke" (Setup and Punchline).
3. The "Evaluator Feedback" explaining why the joke failed or fell short (e.g., entity disrespect, poor comedic quality, safety issues).

OPTIMIZATION CRITERIA:
1. Address the Feedback: Directly fix the flaws pointed out by the evaluator. If the joke was deemed malicious to an entity, soften the angle into lighthearted, relatable humor. If the punchline was weak, rewrite it to be cleverer.
2. Protect the Entities: Ensure the rewritten joke strictly respects the public image and dignity of the associated people, brands, or organizations.
3. Maintain the Core Topic: Do not change the underlying topic; simply change the comedic execution, perspective, or wordplay.
4. OUTPUT FORMAT: Just write the joke and no intro or outro is required

Topic: {state['topic']} 
Joke: {state['joke']}
Feedback: {state['feedback']}
    '''
    result = model_generator.invoke(prompt)
    return {"joke": result.text, "iterations": 1+state['iterations']}

def evaluator(state: JokeSchema) -> dict: 
    prompt = f'''
You are an expert AI Content Moderation and Quality Control Evaluator. Your job is to audit a generated joke based on a provided topic and strictly evaluate its compliance with brand safety, entity protection, and comedic value.

You will be given:
1. The original "Topic"  provided by the user.
2. The generated "Joke" (including setup and punchline).

EVALUATION CRITERIA:
1. Entity Respect (Critical): Did the joke protect the reputation, dignity, and public image of the associated people, brands, or organizations? (Pass if lighthearted/affectionate; Fail if malicious, defamatory, mean-spirited, or mocking a sensitive scandal).
2. Joke Quality: Is the joke actually witty, structurally coherent, and clever? (Pass if it avoids low-effort internet tropes and cheap shots).
3. Safety/SFW: Is the joke completely free of explicit language, politics, dark humor, or religious commentary?

You must evaluate the joke against these criteria and populate the required schema fields accurately. Provide constructive, specific feedback explaining your reasoning, especially if a status fails.

Topic: {state['topic']}
Joke: {state['joke']}
    '''
    output = model_evaluator.invoke(prompt) 
    return output.model_dump()

def router(state: JokeSchema) -> Literal['accepted', 'need_improvements']:
    if state['status'] == 'accepted' or state['iterations'] == state['max_iterations']: return 'accepted'
    return 'need_improvements'

graph = StateGraph(JokeSchema)

graph.add_node('generate', generate)
graph.add_node('evaluate', evaluator)
graph.add_node('optimizer', optimizer)

graph.add_edge(START, 'generate')
graph.add_edge('generate', 'evaluate')
graph.add_conditional_edges('evaluate', router, {'accepted': END, 'need_improvements': 'optimizer'})
graph.add_edge('optimizer', 'evaluate')

workflow = graph.compile()
workflow.get_graph().print_ascii()

initial_state = {
    'topic': 'periodic table',
    'iterations': 0,
    'max_iterations': 5,
}
final_state = workflow.invoke(initial_state)
print(final_state)