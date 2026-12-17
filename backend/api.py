"""FastAPI backend exposing the OpenRouter agent and YAML configuration."""

from __future__ import annotations

import json
from typing import Iterator, List, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.agent import AgentResponse, run_agent, stream_agent
from backend.config_loader import load_config
from backend.llm import FreeModelInfo, fetch_free_models

app = FastAPI(title="OpenRouter Free Agent API", version="0.1.0")


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    history: List[ChatMessage] = Field(default_factory=list)
    model_override: Optional[str] = None
    enable_tools: Optional[bool] = None


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/config")
def get_config() -> dict:
    """Return active YAML configuration so frontends can display current settings."""
    return load_config().model_dump()


@app.get("/models/free", response_model=List[FreeModelInfo])
def get_free_models(refresh: bool = False) -> List[FreeModelInfo]:
    """List free models currently available on OpenRouter."""
    return fetch_free_models(force_refresh=refresh)


@app.post("/chat", response_model=AgentResponse)
def chat(request: ChatRequest) -> AgentResponse:
    """Run the agent loop for a user message and optional conversation history."""
    try:
        history = [msg.model_dump() for msg in request.history]
        return run_agent(
            user_message=request.message,
            history=history,
            model_override=request.model_override,
            enable_tools=request.enable_tools,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/chat/stream")
def chat_stream(request: ChatRequest) -> StreamingResponse:
    """Stream agent tokens and tool events as Server-Sent Events (SSE)."""
    history = [msg.model_dump() for msg in request.history]

    def event_generator() -> Iterator[str]:
        try:
            for event in stream_agent(
                user_message=request.message,
                history=history,
                model_override=request.model_override,
                enable_tools=request.enable_tools,
            ):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:
            error_event = {"type": "error", "detail": str(exc)}
            yield f"data: {json.dumps(error_event)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
