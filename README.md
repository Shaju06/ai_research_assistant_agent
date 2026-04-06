# AI Research Assistant Agent

A simple research assistant built with LangGraph, LangChain, and Groq. The agent keeps conversation history in memory, can search the web for current information, and can save lightweight research notes during a session.

The repository also contains an experimental PDF RAG module for indexing and searching local documents with Chroma, although that part is not currently connected to the main agent loop.

## Features

- Conversational CLI interface
- LangGraph-based agent loop
- Groq-powered chat model
- Tavily web search tool for current information
- In-memory note saving and retrieval tools
- In-memory conversation history across the active session
- Optional PDF ingestion and semantic search with Chroma

## Project Structure

```text
ai_research_assistant_agent/
├── main.py
├── requirements.txt
├── README.md
└── agent/
    ├── graph.py
    ├── llm.py
    ├── memory.py
    ├── rag.py
    └── tools.py
```

## How It Works

### Main flow

1. `main.py` starts a command-line chat loop.
2. User messages are added to `ConversationMemory`.
3. The full message history is sent into a LangGraph workflow.
4. The LLM decides whether to answer directly or call tools.
5. If tool calls are requested, the graph executes them and sends results back to the LLM.
6. The final response is printed and added back to memory.

### Core modules

- `agent/graph.py`: Builds the LangGraph workflow and handles LLM/tool routing.
- `agent/llm.py`: Creates the Groq chat model instance.
- `agent/memory.py`: Stores system, user, and assistant messages in memory.
- `agent/tools.py`: Defines web search and note-taking tools.
- `agent/rag.py`: Loads PDFs into Chroma and exposes a document search tool.

## Requirements

- Python 3.10+
- A Groq API key
- A Tavily API key for web search

## Installation

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/Shaju06/ai_research_assistant_agent.git
cd ai_research_assistant_agent
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
LLM_MODEL=llama-3.3-70b-versatile
```

`LLM_MODEL` is optional. If omitted, the code defaults to `llama-3.3-70b-versatile`.

## Running the Assistant

Start the CLI app:

```bash
python main.py
```

You should see:

```text
AI Research Assistant — Powered by LangGraph
Commands: 'quit' to exit, 'history' to see memory
```

### Supported commands

- `quit`: Exit the assistant
- `history`: Print the current in-memory conversation history

## Available Tools

### Web search

The agent uses Tavily search to fetch up-to-date information from the web.

### Save note

The `save_note` tool stores useful findings in an in-memory list during the current run.

### Get notes

The `get_notes` tool returns the notes collected so far in the current session.

## Optional PDF RAG Support

The repository includes a document indexing module in `agent/rag.py`.

It can:

- Load PDF files with `PyPDFLoader`
- Split documents into chunks
- Store embeddings in Chroma
- Search indexed content semantically

Example usage from a Python shell:

```python
from agent.rag import load_document, search_documents

load_document("sample.pdf")
print(search_documents.invoke({"query": "What are the main findings?"}))
```

Indexed vectors are persisted under `./chroma_db`.

## Current Limitations

- The PDF RAG tool is present in the codebase but is not connected to `agent/graph.py` yet.
- Conversation memory and notes are stored only in memory and are lost when the program exits.
- The current `requirements.txt` may need additional packages depending on your environment, because the code imports integrations such as Groq, Tavily, Chroma, and PDF/embedding utilities.

## Possible Improvements

- Wire `search_documents` into the active tool list
- Add persistent memory and note storage
- Add support for loading documents from the CLI
- Add better error handling for missing API keys and failed tool calls
- Add tests for the graph, tools, and memory behavior

## Example Use Cases

- Research a company, topic, or market trend
- Search for current events with citations from web results
- Save important findings during a research session
- Query uploaded PDFs after indexing them with the RAG module

## License

No license file is currently included in this repository. Add one if you plan to share or reuse the project publicly.
