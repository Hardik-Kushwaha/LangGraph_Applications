from langchain_google_genai import ChatGoogleGenerativeAI
from pathlib import Path
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated, List, Literal
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
import operator
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage 
from langgraph.types import Send
from langchain_core.output_parsers import StrOutputParser
from langchain_tavily import TavilySearch
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import os 
os.environ['LANGSMITH_PROJECT'] = 'Quatrain Application'
load_dotenv()

# ---------Schemas-----------
class Section(BaseModel):
    tone: str = Field(description="Tone of the section e.g. 'Humor', 'Romantic', 'Heartbroken', etc")
    depth: str = Field(description="Depth of the section e.g. 'Suface', 'Medium', 'Philosopical', 'Historical' etc")
    section: str = Field(descripiton='Brief description of section in 1-2 line what need to written, from which perspective etc')


class AgentPlan(BaseModel):
    title: str = Field(description='Title of the Poem')
    audience: str = Field(description='Who will be the audience for this Poem')
    sections: List[Section]

class SearchDetail(BaseModel):
    title: str = Field(description='Title of the seach result')
    content: str = Field(description='Content of the search result')
    url: str = Field(description='URL of the search result')

class StateSchema(TypedDict):
    topic: str 
    need_research: bool 
    search_queries: List[str]
    research_details: List[dict]
    plan: AgentPlan
    sections: Annotated[List[str], operator.add]
    final_draft: str

class ResearchSchema(BaseModel):
    need_research: bool = Field(description='Does the given topic need research')
    queries: List[str] = Field(description='List of queries that need to searched online for research purpose', default_factory=list)

# ----------Nodes-----------
def router(state: StateSchema) -> dict:
    messages = [SystemMessage(content=NEED_RESEARCH_TEMPLATE), HumanMessage(content=f"Input Topic: {state['topic']}")]
    response: ResearchSchema = model.with_structured_output(ResearchSchema).invoke(messages)
    return {'need_research': response.need_research, 'search_queries': response.queries}

def research_node(state: StateSchema) -> dict: 
    search_results = []
    for query in state['search_queries']: 
        result = tav_search.invoke({'query': query})['results']
        for response in result:
            res = {
                'title': response['title'],
                'url': response['url'],
                "content": response['content']
            }
            search_results.append(res)
    return {'research_details': search_results}

def orchestrator(state: StateSchema) -> dict: 
    if state['need_research']: research_str = "\n\n".join([f"- Title: {r['title']}\n  Content: {r['content']}" for r in state.get('research_details', [])])
    else: research_str = ''
    human_content = f"Topic: {state['topic']}\n\nResearch Details:\n{research_str if research_str else 'No research required for this topic.'}"
    messages = [SystemMessage(content=ORCHESTRATOR_TEMPLATE), HumanMessage(content=human_content)]
    plan: AgentPlan = model.with_structured_output(AgentPlan).invoke(messages)
    return {'plan': plan}

def fanout(state: StateSchema):
    return [Send('worker', {
        'section': task, 
        'topic': state['topic'], 
        'plan': state['plan'],
        'research_details': state.get('research_details', []) 
        }) for task in state['plan'].sections]

def worker_node(payload: dict) -> dict: 
    section_desc = payload['section'].section
    tone = payload['section'].tone
    depth = payload['section'].depth
    topic = payload['topic']
    research_str = "\n\n".join([f"-Title: {r['title']}\nContent: {r['content']}" for r in payload.get('research_details', [])])
    
    human_content = (
        f"Topic: {topic}\n"
        f"Target Section Blueprint: {section_desc}\n"
        f"Tone: {tone} | Depth: {depth}\n\n"
        f"Research Context:\n{research_str if research_str else 'None provided.'}"
    )
    messages = [ SystemMessage(content=WORKER_TEMPLATE), HumanMessage(content=human_content)]
    chain = model | parser
    response = chain.invoke(messages)
    return {'sections': [response]}

def reducer_node(state: StateSchema) -> dict:
    body = '\n\n'.join(state['sections'])
    title = state['plan'].title
    final = f"# {title}\n\n{body}\n"
    # Save to file
    filename = "".join(c if c.isalnum() or c in (" ", "_", "-") else "" for c in title)
    filename = filename.strip().lower().replace(" ", "_") + ".md"
    Path(filename).write_text(final, encoding="utf-8")
    return {'final_draft': final}

def need_research(state: StateSchema) -> bool: return state['need_research']

# ----------Tools-----------
conn = sqlite3.connect('quatrain_app.db', check_same_thread=False)
sqlite_cp = SqliteSaver(conn=conn)
model = ChatGoogleGenerativeAI(model='gemini-3.5-flash')
model = ChatGroq(model='llama-3.3-70b-versatile')
parser = StrOutputParser()
tav_search = TavilySearch(max_results=2)

# ----------Template--------
NEED_RESEARCH_TEMPLATE = """
You are an AI research judge for a Hindi/Urdu Poetry (Quatrain) generator.
Analyze the given topic to decide if it requires web research (e.g., historical facts, specific cultural figures, existing famous shers/ghazals for reference).

Respond ONLY using the structured schema:
- need_research: true/false
- queries: List of 1-3 precise search strings (only if need_research is true, else empty).
"""
ORCHESTRATOR_TEMPLATE = """
You are an expert Poetry Director outlining a Hindi/Urdu poem based on the user's topic and provided research data.
Break down the topic into a structured blueprint where each section corresponds to exactly ONE quatrain (4-line stanza).

Input Data:
- Topic: Topic is given by the user 
- Research Details: Use this context to infuse authentic themes, cultural references, or historical depth into the plan.

Constraints:
- Determine a fitting title and target audience.
- Design an array of 'sections'. Each section must represent a single quatrain with a specific tone (e.g., Ishq, Sufi, Inquilab) and blueprint.

Respond strictly matching the AgentPlan schema.
"""
WORKER_TEMPLATE = """
You are a master Shayar (poet). Write exactly ONE quatrain (4-line stanza) based on the assigned section blueprint, topic, and provided research context.

Input Data:
- Topic: User defined topic
- Agent Plan: Overall plan for the poem
- Section: Particular Section that you have to write
- Research Context: Extract historical facts, famous metaphors, or linguistic nuances from this data to enrich your verses.

STRICT RULES:
1. Script: Use ONLY Latin script (Roman Hindi/Urdu, e.g., "Dil-e-nadaan tujhe hua kya hai").
2. Structure: Exactly 1 Quatrains (4 lines). Maintain rhythm and rhyme (AABB or AABA).
3. Formatting: Use Markdown. Bold emotional or impactful words. Present as a distinct block.
4. Language: A rich, poetic blend of Hindi/Urdu vocabulary matching the requested tone/depth.

Output ONLY the formatted 4-line quatrain. Do not include titles, notes, or explanations.
"""

app = (
    StateGraph(StateSchema)
    .add_node('router', router)
    .add_node('research', research_node)
    .add_node('orchestrator', orchestrator)
    .add_node('worker', worker_node)
    .add_node('reducer', reducer_node)
    .add_edge(START, 'router')
    .add_conditional_edges('router', need_research, {True: 'research', False: 'orchestrator'})
    .add_edge('research', 'orchestrator')
    .add_conditional_edges('orchestrator', fanout, ['worker'])
    .add_edge('worker', 'reducer')
    .add_edge('reducer', END)
    .compile(checkpointer=sqlite_cp)
)
app.get_graph().print_ascii()

CONFIG = {
    'configurable': {
        'thread_id': 'th-1'
    }
}
final = app.invoke({'topic': 'Evolution of love from medieval to 21st century'}, config=CONFIG)['final_draft']
print(final)