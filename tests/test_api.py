"""FastAPI endpoint tests using TestClient (no live API calls)."""

from __future__ import annotations

import json
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.agent import AgentResponse, ToolTraceEntry
from backend.api import app
from backend.llm import FreeModelInfo

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_config_endpoint():
    resp = client.get("/config")
    assert resp.status_code == 200
    data = resp.json()
    assert data["llm"]["default_model"] == "openrouter/free"
    assert "calculate" in data["tools"]["enabled"]


def test_chat_endpoint_returns_agent_response():
    mocked = AgentResponse(
        reply="Hello from mocked agent!",
        model_used="openrouter/free",
        steps=1,
        tool_trace=[
            ToolTraceEntry(step=1, tool="calculate", arguments={"expression": "2+2"}, result="4")
        ],
    )
    with patch("backend.api.run_agent", return_value=mocked) as mock_run:
        resp = client.post("/chat", json={"message": "Hi", "history": []})

    assert resp.status_code == 200
    body = resp.json()
    assert body["reply"] == "Hello from mocked agent!"
    assert body["tool_trace"][0]["result"] == "4"
    mock_run.assert_called_once()


def test_chat_endpoint_rejects_empty_message():
    resp = client.post("/chat", json={"message": "", "history": []})
    assert resp.status_code == 422


def test_chat_stream_endpoint_emits_sse_events():
    fake_events = [
        {"type": "token", "content": "Hello "},
        {"type": "token", "content": "world!"},
        {"type": "done", "model_used": "openrouter/free", "steps": 1, "tool_trace": []},
    ]
    with patch("backend.api.stream_agent", return_value=iter(fake_events)):
        resp = client.post("/chat/stream", json={"message": "Hi", "history": []})

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    parsed = [
        json.loads(line[6:])
        for line in resp.text.splitlines()
        if line.startswith("data: ")
    ]
    assert parsed == fake_events


def test_chat_stream_endpoint_emits_error_event_on_failure():
    def broken_stream(**kwargs):
        raise RuntimeError("OpenRouter unavailable")
        yield  # pragma: no cover

    with patch("backend.api.stream_agent", side_effect=broken_stream):
        resp = client.post("/chat/stream", json={"message": "Hi", "history": []})

    assert resp.status_code == 200
    parsed = [
        json.loads(line[6:])
        for line in resp.text.splitlines()
        if line.startswith("data: ")
    ]
    assert parsed == [{"type": "error", "detail": "OpenRouter unavailable"}]


def test_free_models_endpoint():
    mocked = [
        FreeModelInfo(id="openrouter/free", name="OpenRouter Free Auto-Router", supports_tools=True),
        FreeModelInfo(id="vendor/chat:free", name="Vendor Chat", supports_tools=False),
    ]
    with patch("backend.api.fetch_free_models", return_value=mocked) as mock_fetch:
        resp = client.get("/models/free?refresh=true")

    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 2
    assert data[1]["id"] == "vendor/chat:free"
    assert data[1]["supports_tools"] is False
    mock_fetch.assert_called_once_with(force_refresh=True)
