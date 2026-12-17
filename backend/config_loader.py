"""Load reusable YAML configuration and Markdown prompt files."""

from __future__ import annotations

from pathlib import Path
from typing import List

import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class AppMeta(BaseModel):
    name: str = "OpenRouter Free Agent"
    version: str = "0.1.0"


class LLMConfig(BaseModel):
    default_model: str = "openrouter/free"
    fallback_models: List[str] = Field(default_factory=lambda: ["openrouter/free"])
    temperature: float = 0.2
    max_tokens: int = 1024
    max_retries: int = 3
    retry_backoff_seconds: float = 2.0


class AgentSettings(BaseModel):
    max_steps: int = 5
    system_prompt_path: str = "prompts/system_prompt.md"
    knowledge_dir: str = "knowledge"


class ToolsConfig(BaseModel):
    enabled: List[str] = Field(
        default_factory=lambda: [
            "list_knowledge_files",
            "read_knowledge_file",
            "search_knowledge",
            "calculate",
            "web_search",
            "fetch_webpage",
            "search_wikipedia",
            "search_arxiv",
            "get_weather",
            "get_stock_info",
            "search_github_repos",
        ]
    )


class AppConfig(BaseModel):
    app: AppMeta = Field(default_factory=AppMeta)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)


def load_config(config_path: Path | str | None = None) -> AppConfig:
    """Load and validate configuration from a YAML file."""
    path = Path(config_path) if config_path else PROJECT_ROOT / "config" / "agent.yaml"
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return AppConfig(**raw)


def load_system_prompt(config: AppConfig, base_dir: Path | None = None) -> str:
    """Load the reusable Markdown system prompt referenced by config."""
    root = base_dir or PROJECT_ROOT
    prompt_path = (root / config.agent.system_prompt_path).resolve()
    if not prompt_path.is_file():
        raise FileNotFoundError(f"System prompt not found: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8").strip()
