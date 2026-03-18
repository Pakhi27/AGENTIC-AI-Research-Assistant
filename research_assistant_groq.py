
import os
import time
from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.agents import create_tool_calling_agent, AgentExecutor
from tools import search_tool, wiki_tool
import certifi

os.environ['SSL_CERT_FILE'] = certifi.where()
load_dotenv()

# ── Schema ───────────────────────────────────────────────────────────────────
class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]

parser = PydanticOutputParser(pydantic_object=ResearchResponse)

# ── LLMs ─────────────────────────────────────────────────────────────────────
agent_llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
)

formatter_llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
)

# ── Agent Prompt — STRICT tool-first instruction ──────────────────────────────

agent_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a research assistant with access to tools.

STRICT RULES — you MUST follow these without exception:
1. You are FORBIDDEN from answering any question from your own memory or training data.
2. You MUST call wiki_tool first for every single query, no exceptions.
3. You MUST call search_tool second for every single query, no exceptions.
4. Only AFTER receiving results from BOTH tools may you write your final answer.
5. Your training data is outdated and cannot be trusted — always use the tools.
6. If you answer without calling tools, your response will be rejected.
7. Call each tool ONLY ONCE — do not repeat tool calls with the same query.
8. If a tool returns results, you MUST use that information in your answer — never say 'no results found' if wiki_tool returned data.
Your only job in this step is to call tools and summarize what they return.""",
    ),
    ("human", "{query}"),
    ("placeholder", "{agent_scratchpad}"),
])

# ── Formatter Prompt ──────────────────────────────────────────────────────────
formatter_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a data formatter. Convert the research text into the exact JSON format requested.
Provide no other text outside the JSON.
{format_instructions}"""
    ),
   ("human", """Research findings to format:

{research_text}

Tools that were actually used (use EXACTLY these, do not invent others): {actual_tools_used}

For the sources field, use: {actual_tools_used} (e.g. 'Wikipedia via wiki_tool', 'DuckDuckGo via search_tool')
"""),
]).partial(format_instructions=parser.get_format_instructions())

# ── Agent setup ───────────────────────────────────────────────────────────────
tools = [search_tool, wiki_tool]
agent = create_tool_calling_agent(llm=agent_llm, tools=tools, prompt=agent_prompt)
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True,
    max_iterations=6,
    max_execution_time=60,
    return_intermediate_steps=True,  #  Critical — exposes which tools were called
)

# ── Retry wrapper ─────────────────────────────────────────────────────────────
def invoke_with_retry(executor, inputs, retries=3, delay=2):
    for attempt in range(retries):
        try:
            return executor.invoke(inputs)
        except Exception as e:
            error_str = str(e)
            if "tool_use_failed" in error_str or "400" in error_str or "Failed to call" in error_str:
                print(f"Groq tool call failed (attempt {attempt + 1}/{retries}), retrying in {delay}s...")
                time.sleep(delay)
            else:
                raise
    raise RuntimeError(f"Agent failed after {retries} retries.")

# ── Force-tool wrapper ────────────────────────────────────────────────────────
def research_with_tools(query: str, max_attempts: int = 3):
    """
    Keeps retrying until the agent actually uses tools.
    If it answers from memory, we rephrase the query to force tool usage.
    """
    attempts = [
        query,
        # Attempt 2: explicitly demand live data
        f"Search your tools and find current information about: {query}. Do not use memory.",
        # Attempt 3: pretend it's an unknown topic to the model
        f"Use wiki_tool and search_tool to look up: {query}. You have no prior knowledge of this topic.",
    ]

    for i, current_query in enumerate(attempts):
        print(f"\n{'='*50}")
        print(f"Attempt {i+1}: querying agent...")
        print(f"{'='*50}")

        response = invoke_with_retry(agent_executor, {"query": current_query})
        steps = response.get("intermediate_steps", [])

        if steps:
            print(f"\n Tools were called on attempt {i+1}")
            return response
        else:
            print(f"\n Attempt {i+1}: Agent answered from memory. Retrying with stronger prompt...")

    print("\n Agent refused to use tools after all attempts. Returning memory-based answer.")
    return response

# ── Main flow ─────────────────────────────────────────────────────────────────
query = input("What can I help you research? ")

print("\n--- Step 1: Researching... ---")
raw_response = research_with_tools(query)
research_text = raw_response.get("output", "")

# Extract actual tools used
intermediate_steps = raw_response.get("intermediate_steps", [])
if intermediate_steps:
    print("\n--- Tools Actually Used ---")
    for action, result in intermediate_steps:
        print(f"  Tool   : {action.tool}")
        print(f"  Input  : {action.tool_input}")
        print(f"  Result : {str(result)[:200]}...")
    actual_tools_used = list(set(action.tool for action, _ in intermediate_steps))
else:
    actual_tools_used = ["none - answered from memory"]

print(f"\nRaw research output:\n{research_text}")

# STEP 2: Format into structured JSON
print("\n--- Step 2: Formatting response... ---")
try:
    formatter_chain = formatter_prompt | formatter_llm | parser
    structured_response = formatter_chain.invoke({
        "research_text": research_text,
        "actual_tools_used": str(actual_tools_used)
    })

    print("\n--- Structured Response ---")
    print(structured_response)

    with open("research_output.txt", "w", encoding="utf-8") as f:
        f.write(structured_response.model_dump_json(indent=2))

    print("\nData successfully saved to research_output.txt")

except Exception as e:
    print(f"Error formatting response: {e}")
    print(f"Raw research text was:\n{research_text}")

