# This file defines the three tools the agent can call — think of them as functions the AI is allowed to use.
# from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.tools import tool,StructuredTool
from pydantic import BaseModel, Field
from datetime import datetime
from ddgs import DDGS

# DuckDuckGoSearchRun is a wrapper around the DuckDuckGo search engine — it lets the agent search the live web without needing an API key.
# search_runner = DuckDuckGoSearchRun(backend="text")

# WikipediaAPIWrapper connects to Wikipedia's API — top_k_results=1 means only fetch the top 1 result, and doc_content_chars_max=100 limits the response to 100 characters to keep it short and fast.
wiki_runner = WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=1000)

# The @tool decorator is the key part — it converts a regular Python function into a LangChain tool that the agent can discover and call
# . It automatically reads the function name (becomes the tool's name), the type hints (query: str), and the docstring ("""Search the web...""") to build a JSON schema that gets sent to the LLM so it knows what tools are available and how to call them.
# @tool
# def search_tool(query: str) -> str:
#     """Search the web for current information on any topic."""
#     return search_runner.run(query)

# @tool
# def wiki_tool(query: str) -> str:
#     """Search Wikipedia for detailed information on any topic."""
#     return wiki_runner.run(query)

# @tool
# def save_tool(data: str) -> str:
#     """Saves structured research data to a text file."""
#     timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
#     formatted_text = f"--- Research Output ---\nTimestamp: {timestamp}\n\n{data}\n\n"
#     with open("research_output.txt", "a", encoding="utf-8") as f:
#         f.write(formatted_text)
#     return "Data successfully saved to research_output.txt"
# # search_tool — calls DuckDuckGo with the query and returns live web results as a string. wiki_tool — calls Wikipedia and returns a short summary. save_tool — doesn't search anything, instead it takes the final research data as a string, adds a timestamp using datetime.now(), and appends it to research_output.txt using "a" mode (append, not overwrite) so previous research is never lost.

# ✅ Direct ddgs function — no LangChain wrapper needed
def run_search(query: str) -> str:
    try:
        with DDGS() as ddgs:
            results = ddgs.text(query, max_results=5)
            if not results:
                return "No results found"
            return "\n\n".join(
                f"Title: {r['title']}\nSummary: {r['body']}\nURL: {r['href']}"
                for r in results
            )
    except Exception as e:
        return f"Search failed: {str(e)}"
    
# --- Explicit input schemas (Groq requires clean, strict JSON schemas) ---
class SearchInput(BaseModel):
    query: str = Field(description="The search query to look up on the web")

class WikiInput(BaseModel):
    query: str = Field(description="The topic to search for on Wikipedia")

class SaveInput(BaseModel):
    data: str = Field(description="The structured research data to save")


# --- Tools defined via StructuredTool for full control over name/description ---
search_tool = StructuredTool(
    name="search_tool",           
    description="Search the web for current information on any topic.",
    func=run_search,
    args_schema=SearchInput,
)

wiki_tool = StructuredTool(
    name="wiki_tool",
    description="Search Wikipedia for detailed information on any topic.",
    func=lambda query: wiki_runner.run(query),
    args_schema=WikiInput,
)

def _save(data: str) -> str:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted_text = f"--- Research Output ---\nTimestamp: {timestamp}\n\n{data}\n\n"
    with open("research_output.txt", "a", encoding="utf-8") as f:
        f.write(formatted_text)
    return "Data successfully saved to research_output.txt"

save_tool = StructuredTool(
    name="save_tool",
    description="Saves structured research data to a text file.",
    func=_save,
    args_schema=SaveInput,
)

