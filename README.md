# OpenRouter Free Agent Starter

A minimal GenAI agent app built with **Python (FastAPI + Streamlit)**, **OpenRouter free models**, **YAML/Markdown reusable configuration & knowledge files**, and **pytest** unit tests.

## Project Structure

```text
openrouter_agent_app/
├── AGENTS.md                   # Reusable guide for coding LLMs working on this repo
├── config/
│   └── agent.yaml              # Model, retry, max_steps, and tool settings
├── prompts/
│   └── system_prompt.md        # Reusable Markdown system prompt
├── knowledge/
│   ├── app_guide.md            # Reusable Markdown reference doc for the agent
│   └── prompt_templates.yaml   # Reusable YAML prompt templates for the agent
├── backend/
│   ├── config_loader.py        # Loads YAML config & Markdown system prompt
│   ├── llm.py                  # OpenRouter client with 429 retries & fallbacks
│   ├── tools.py                # Safe tools (local docs, DuckDuckGo web search, webpage fetch, Wikipedia/arXiv/Open-Meteo/yfinance/GitHub APIs, math)
│   ├── agent.py                # Tool-calling agent loop
│   └── api.py                  # FastAPI endpoints (/health, /config, /models/free, /chat, /chat/stream)
├── frontend/
│   └── app.py                  # Streamlit chat UI
└── tests/
    ├── test_agent.py           # Mocked unit tests (0 OpenRouter API quota used)
    └── test_api.py             # FastAPI endpoint tests
```

## Quick Start

1. **Create a virtual environment & install dependencies:**
   ```bash
   cd openrouter_agent_app
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configure your OpenRouter API key:**
   ```bash
   copy .env.example .env
   ```
   Edit `.env` and add your `OPENROUTER_API_KEY`.

3. **Run the FastAPI backend (Terminal 1):**
   ```bash
   uvicorn backend.api:app --reload --port 8000
   ```

4. **Run the Streamlit frontend (Terminal 2):**
   ```bash
   streamlit run frontend/app.py
   ```

5. **Run unit tests (uses mocks, 0 API quota consumed):**
   ```bash
   pytest
   ```
   To run live OpenRouter integration tests (requires `OPENROUTER_API_KEY`):
   ```bash
   pytest -m integration
   ```
