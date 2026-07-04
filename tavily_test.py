from langchain_tavily import TavilySearch
from dotenv import load_dotenv

load_dotenv()

search = TavilySearch()
result = search.invoke({'query': 'Capital of india'})
print(result)