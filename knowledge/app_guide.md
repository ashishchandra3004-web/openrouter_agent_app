# Reusable Knowledge Base: Project & OpenRouter Guide

## Overview
This app uses a Python backend (**FastAPI**) and a Python frontend (**Streamlit**) connected to **OpenRouter** (`https://openrouter.ai/api/v1`).

## Free Tier Limits
- **Requests per minute (RPM):** 20 RPM
- **Requests per day (RPD):** 50 RPD for standard free accounts (1,000 RPD if the account has purchased at least $10 in historical credits).
- Failed requests also count toward the daily cap.

## How to Reuse `.yaml` and `.md` Files
- `config/agent.yaml`: Controls the default model (`openrouter/free`), fallback models, temperature, `max_steps`, and enabled tools.
- `prompts/system_prompt.md`: Controls the assistant's persona, instructions, and output style.
- `knowledge/*.md` or `knowledge/*.yaml`: Drop any reference docs, SOPs, or domain specs into `knowledge/` and the agent can read them on demand via its tools.
