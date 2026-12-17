# AGENTS.md — Coding Agent & LLM Instructions

This file is a reusable guide for any LLM or developer working in this repository.

## Stack
- **Backend & Agent:** Python + FastAPI + `openai` SDK pointed at OpenRouter (`https://openrouter.ai/api/v1`)
- **Frontend:** Streamlit (`frontend/app.py`)
- **Config & Prompts:** YAML (`config/agent.yaml`) and Markdown (`prompts/system_prompt.md`, `knowledge/*.md`)
- **Testing:** `pytest` (unit tests mock OpenRouter so they use 0 free-tier API quota)

## Commands
- Install dependencies: `pip install -r requirements.txt`
- Run FastAPI backend: `uvicorn backend.api:app --reload --port 8000`
- Run Streamlit frontend: `streamlit run frontend/app.py`
- Run unit tests: `pytest`
- Run live integration tests (uses real OpenRouter quota): `pytest -m integration`

## Conventions
- Keep all secrets in `.env` (never hardcode `OPENROUTER_API_KEY`).
- Keep model names, retries, and prompts in `config/agent.yaml` and `prompts/*.md` instead of hardcoding them in Python.
- Keep `read_knowledge_file` restricted to `knowledge/` to prevent path traversal.
