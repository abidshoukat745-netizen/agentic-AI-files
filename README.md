# Agentic AI Practice

Two LangGraph-based agents built while learning agentic AI concepts.

## Projects
- `app.py` — Simple agent with weather lookup and math tools (ReAct loop, manual graph)
- `main.py` — Flight checking and booking agent (multi-tool reasoning)

## Setup
1. Clone repo
2. `uv sync` (or `pip install -r requirements.txt`)
3. Copy `.env.example` to `.env` and add your Groq API key
4. Run: `python app.py` or `python main.py`

## Concepts practiced
- ReAct pattern, tool calling, state graphs
- Human-in-the-loop approval flows
- Multi-tool reasoning