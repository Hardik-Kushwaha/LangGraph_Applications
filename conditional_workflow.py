from langgraph.graph import START,StateGraph,END
from typing import TypedDict, Literal
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

class StateSchema(TypedDict):
    feedback: str
    sentiment: str
    diagnosis: dict
    response: str 

class SentimentAnalysis(BaseModel):
    sentiment: Literal['positive','negative'] = Field(description='Sentiment of the feedback')

class Diagnosis(BaseModel):
    priority: Literal['low','medium','high'] = Field(description='What the priority/urgency based on feedback')
    category: Literal['UX','Bug','Technical','Product','Hardware'] = Field(description='What is the category of issue based on the feedback')
    summary: str = Field(description='Summary of the feedback')

model = ChatGoogleGenerativeAI(model='gemini-2.5-flash')
sentiment_parser = PydanticOutputParser(pydantic_object=SentimentAnalysis)
diagnosis_parser = PydanticOutputParser(pydantic_object=Diagnosis)

def find_sentiment(state: StateSchema) -> dict:
    prompt = PromptTemplate(
        template = "based on the following feedback find the sentiment of it\n feedback: {feedback}\n {format_instructions}",
        partial_variables={'feedback': state['feedback'], 'format_instructions': sentiment_parser.get_format_instructions()}
    )
    chain = prompt | model | sentiment_parser
    sentiment = chain.invoke({}).model_dump()['sentiment']
    return {'sentiment': sentiment}

def positive_response(state: StateSchema) -> dict:
    prompt = f"You are an application chatbot\n Write a response for this positive feedback by user in 1 or 2 sentences: {state['feedback']}"
    response = model.invoke(prompt)
    return {'response': response.content}

def negative_response(state: StateSchema) -> dict: 
    prompt = f"You are an application chatbot\n Write a response for this negative feedback by the user in 1 or 2 sentences: {state['diagnosis']['summary']}"
    response = model.invoke(prompt)
    return {'response': response.content}

def run_diagnosis(state: StateSchema) -> dict:
    prompt = f"Run the diagnosis on the following feedback: {state['feedback']} {diagnosis_parser.get_format_instructions()}"
    chain = model | diagnosis_parser 
    output = chain.invoke(prompt)
    return {'diagnosis': output.model_dump()}

def route(state: StateSchema) -> Literal['run_diagnosis','positive_response']:
    if state['sentiment'] == 'positive': return 'positive_response'
    return 'run_diagnosis'

graph = StateGraph(StateSchema)

graph.add_node('find_sentiment', find_sentiment)
graph.add_node('run_diagnosis', run_diagnosis)
graph.add_node('positive_response', positive_response)
graph.add_node('negative_response', negative_response)

graph.add_edge(START, 'find_sentiment')
graph.add_conditional_edges('find_sentiment', route)
graph.add_edge('run_diagnosis', 'negative_response')
graph.add_edge('negative_response', END)
graph.add_edge('positive_response', END)

workflow = graph.compile()
# workflow.get_graph().print_ascii()

feedback = 'camera is not working'
initial_state = {'feedback': feedback}
final_state = workflow.invoke(initial_state)
print(final_state['feedback'])
print(final_state['sentiment'])
print(final_state['diagnosis'])
print(final_state['response'])
# print(final_state)