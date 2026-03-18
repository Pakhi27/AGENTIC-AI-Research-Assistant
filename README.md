# Agentic AI Research Assistant (Groq + LangChain)

## Overview

This project is an Agentic AI Research Assistant built using LangChain and Groq LLMs. It enforces strict tool usage to generate accurate and structured research outputs.

Unlike typical AI systems, this assistant does not rely on model memory. Instead, it forces the use of external tools such as Wikipedia and web search before generating any response. The final output is structured in JSON format.

---

## Key Idea

The system ensures that responses are:
- Based on real-time data
- Generated only after using tools
- Structured and reliable

The agent is explicitly restricted from answering using its own knowledge and must use tools for every query.

---

## Workflow

User Query  
↓  
Agent Execution Starts  
↓  
Forced Tool Usage  
↓  
Wikipedia Tool (wiki_tool)  
↓  
Web Search Tool (search_tool)  
↓  
Combine Results  
↓  
Generate Research Summary  
↓  
Formatter LLM converts output to structured JSON  
↓  
Save Output to file  
↓  
Final Output displayed  

---

## Components

### 1. Main Controller (research_assistant_groq.py)

- Defines strict agent behavior
- Uses two LLMs:
  - Agent LLM for reasoning and tool usage
  - Formatter LLM for structured output
- Implements:
  - Retry mechanism
  - Forced tool usage logic
  - Output parsing using Pydantic
- Handles:
  - Tool orchestration
  - Response formatting
  - Saving output

---

### 2. Tools (tools.py)

Defines the tools available to the agent:

- wiki_tool: Fetches data from Wikipedia
- search_tool: Performs web search using DuckDuckGo
- save_tool: Saves structured output to a file

Uses StructuredTool with strict input schemas for reliable tool calling.

---

### 3. Output Schema

The system generates output in the following JSON format:
{
"topic": "string",
"summary": "string",
"sources": ["list"],
"tools_used": ["list"]
}

---

### 4. Dependencies

Main libraries used in this project:

- langchain  
- langchain-community  
- langchain-openai  
- langchain-anthropic  
- langchain-groq  
- wikipedia  
- python-dotenv  
- pydantic  

---

## Project Structure

├── research_assistant_groq.py 

├── tools.py 

├── requirements.txt

├── research_output.txt 

├── .env 


---

## Setup Instructions

### 1. Clone the Repository

git clone <your-repo-url>

cd <project-folder>


---

### 2. Create Virtual Environment

## For Windows:

python -m venv myvenv

myvenv\Scripts\activate


## For Mac/Linux:

python3 -m venv myvenv

source myvenv/bin/activate

---

### 3. Install Dependencies
pip install --upgrade pip

pip install -r requirements.txt


---

### 4. Add API Key

Create a `.env` file in the root directory:

GROQ_API_KEY=your_groq_api_key_here


---

### 5. Run the Project

python research_assistant_groq.py
