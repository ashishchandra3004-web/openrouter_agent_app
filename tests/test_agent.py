"""Unit tests for config, tools, retry/fallback LLM wrapper, and agent loop."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from backend.agent import run_agent, stream_agent
from backend.config_loader import LLMConfig, load_config, load_system_prompt
from backend.llm import chat_completion, fetch_free_models, stream_chat_completion
from backend.tools import (
    calculate,
    fetch_webpage,
    get_stock_info,
    get_weather,
    list_knowledge_files,
    read_knowledge_file,
    search_arxiv,
    search_github_repos,
    search_knowledge,
    search_wikipedia,
    web_search,
)


def _make_response(content: str = "", tool_calls=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _make_stream_chunk(content: str | None = None, tool_calls=None):
    delta = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


def _make_stream_tool_delta(index: int, call_id: str | None = None, name: str | None = None, arguments: str | None = None):
    return SimpleNamespace(
        index=index,
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _make_tool_call(call_id: str, name: str, arguments: str):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def test_load_config_and_system_prompt():
    cfg = load_config()
    assert cfg.llm.default_model == "openrouter/free"
    assert cfg.agent.max_steps >= 1
    prompt = load_system_prompt(cfg)
    assert "OpenRouter" in prompt


def test_knowledge_tools_and_path_traversal_guard():
    listing = list_knowledge_files()
    assert "app_guide.md" in listing
    assert "prompt_templates.yaml" in listing

    guide = read_knowledge_file("app_guide.md")
    assert "Free Tier Limits" in guide

    blocked = read_knowledge_file("../config/agent.yaml")
    assert "Access denied" in blocked

    bad_ext = read_knowledge_file("secret.txt")
    assert "Only .md, .yaml, and .yml" in bad_ext


def test_calculate_safe_and_unsafe_inputs():
    assert calculate("2 + 3 * 4") == "14"
    assert calculate("(50 * 30) / 2") == "750.0"

    err_eval = calculate("__import__('os').system('echo hi')")
    assert err_eval.startswith("Error")

    err_pow = calculate("2 ** 5000")
    assert err_pow.startswith("Error")


def test_chat_completion_retries_on_429_then_succeeds():
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [
        RuntimeError("Error code: 429 - rate limit"),
        _make_response("ok after retry"),
    ]
    llm_cfg = LLMConfig(max_retries=3, retry_backoff_seconds=1.0)
    sleeps = []

    resp, model_used = chat_completion(
        messages=[{"role": "user", "content": "hi"}],
        llm_config=llm_cfg,
        client=mock_client,
        sleep_fn=sleeps.append,
    )
    assert resp.choices[0].message.content == "ok after retry"
    assert model_used == "openrouter/free"
    assert len(sleeps) == 1


def test_chat_completion_falls_back_to_second_model():
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [
        ValueError("primary unavailable"),
        _make_response("fallback worked"),
    ]
    llm_cfg = LLMConfig(
        default_model="model-a:free",
        fallback_models=["model-b:free"],
        max_retries=1,
    )

    resp, model_used = chat_completion(
        messages=[{"role": "user", "content": "hi"}],
        llm_config=llm_cfg,
        client=mock_client,
        sleep_fn=lambda _: None,
    )
    assert resp.choices[0].message.content == "fallback worked"
    assert model_used == "model-b:free"


def test_run_agent_executes_tool_and_returns_final_reply():
    tool_call = _make_tool_call("call_1", "calculate", '{"expression": "12 * 12"}')
    responses = iter(
        [
            (_make_response(tool_calls=[tool_call]), "openrouter/free"),
            (_make_response(content="12 * 12 is 144."), "openrouter/free"),
        ]
    )

    result = run_agent(
        user_message="What is 12 * 12?",
        chat_fn=lambda **kwargs: next(responses),
    )

    assert result.reply == "12 * 12 is 144."
    assert result.steps == 2
    assert len(result.tool_trace) == 1
    assert result.tool_trace[0].tool == "calculate"
    assert result.tool_trace[0].result == "144"


def test_run_agent_respects_max_steps():
    cfg = load_config()
    cfg.agent.max_steps = 2
    loop_call = _make_tool_call("call_loop", "list_knowledge_files", "{}")

    result = run_agent(
        user_message="Loop forever",
        config=cfg,
        chat_fn=lambda **kwargs: (_make_response(tool_calls=[loop_call]), "openrouter/free"),
    )

    assert "maximum number of tool steps" in result.reply
    assert result.steps == 2
    assert len(result.tool_trace) == 2


def test_stream_chat_completion_passes_stream_true():
    mock_client = MagicMock()
    fake_stream = iter([_make_stream_chunk(content="hi")])
    mock_client.chat.completions.create.return_value = fake_stream

    stream, model_used = stream_chat_completion(
        messages=[{"role": "user", "content": "hi"}],
        llm_config=LLMConfig(),
        client=mock_client,
    )

    assert stream is fake_stream
    assert model_used == "openrouter/free"
    assert mock_client.chat.completions.create.call_args.kwargs["stream"] is True


def test_stream_agent_streams_tokens_after_tool_call():
    step1_chunks = iter(
        [
            _make_stream_chunk(
                tool_calls=[_make_stream_tool_delta(0, call_id="c1", name="calculate", arguments='{"expr')]
            ),
            _make_stream_chunk(
                tool_calls=[_make_stream_tool_delta(0, arguments='ession": "6 * 7"}')]
            ),
        ]
    )
    step2_chunks = iter(
        [
            _make_stream_chunk(content="The answer "),
            _make_stream_chunk(content="is 42."),
        ]
    )
    streams = iter([(step1_chunks, "openrouter/free"), (step2_chunks, "openrouter/free")])

    events = list(
        stream_agent(
            user_message="What is 6 * 7?",
            stream_fn=lambda **kwargs: next(streams),
        )
    )

    tool_events = [e for e in events if e["type"] == "tool"]
    token_events = [e["content"] for e in events if e["type"] == "token"]
    done_events = [e for e in events if e["type"] == "done"]

    assert len(tool_events) == 1
    assert tool_events[0]["entry"]["tool"] == "calculate"
    assert tool_events[0]["entry"]["result"] == "42"
    assert token_events == ["The answer ", "is 42."]
    assert len(done_events) == 1
    assert done_events[0]["steps"] == 2


def test_run_agent_omits_tools_when_disabled():
    seen_tools = []

    def fake_chat(**kwargs):
        seen_tools.append(kwargs.get("tools"))
        return _make_response(content="Plain reply"), "chat-only:free"

    result = run_agent(
        user_message="Hello",
        model_override="chat-only:free",
        enable_tools=False,
        chat_fn=fake_chat,
    )

    assert result.reply == "Plain reply"
    assert seen_tools == [None]


def test_fetch_free_models_filters_and_falls_back():
    fake_payload = {
        "data": [
            {
                "id": "meta-llama/llama-3.3-70b-instruct:free",
                "name": "Llama 3.3 70B (free)",
                "context_length": 131072,
                "pricing": {"prompt": "0", "completion": "0", "request": "0"},
                "supported_parameters": ["temperature", "tools"],
            },
            {
                "id": "paid/model",
                "name": "Paid Model",
                "pricing": {"prompt": "0.00001", "completion": "0.00002", "request": "0"},
                "supported_parameters": ["tools"],
            },
            {
                "id": "zero/chat-only",
                "name": "Alpha Zero Chat",
                "pricing": {"prompt": "0", "completion": "0"},
                "supported_parameters": ["temperature"],
            },
        ]
    }
    fake_resp = MagicMock()
    fake_resp.json.return_value = fake_payload

    models = fetch_free_models(force_refresh=True, get_fn=lambda *a, **k: fake_resp)
    ids = [m.id for m in models]
    assert ids == [
        "openrouter/free",
        "zero/chat-only",
        "meta-llama/llama-3.3-70b-instruct:free",
    ]
    assert models[1].supports_tools is False
    assert models[2].supports_tools is True

    def failing_get(*args, **kwargs):
        raise ConnectionError("offline")

    fallback = fetch_free_models(force_refresh=True, get_fn=failing_get)
    assert [m.id for m in fallback] == ["openrouter/free"]


def test_search_knowledge_finds_matching_lines():
    out = search_knowledge("50 RPD")
    assert "app_guide.md" in out
    assert "50 RPD" in out


def test_web_search_formats_results():
    fake_hits = [
        {"title": "Python Docs", "href": "https://docs.python.org", "body": "Official docs."}
    ]
    out = web_search("python docs", max_results=3, search_fn=lambda q, n: fake_hits)
    assert "Python Docs" in out
    assert "https://docs.python.org" in out
    assert "Official docs." in out


def test_fetch_webpage_strips_html_and_blocks_localhost():
    blocked = fetch_webpage("http://127.0.0.1:8000/secret")
    assert "not allowed" in blocked.lower()

    fake_resp = MagicMock()
    fake_resp.headers = {"content-type": "text/html; charset=utf-8"}
    fake_resp.text = "<html><head><title>Demo</title><script>bad()</script></head><body><p>Hello world</p></body></html>"

    out = fetch_webpage(
        "https://example.com/page",
        get_fn=lambda *a, **k: fake_resp,
        validate_host=False,
    )
    assert "Title: Demo" in out
    assert "Hello world" in out
    assert "bad()" not in out


def test_domain_api_tools_with_mocks():
    wiki_search_resp = MagicMock()
    wiki_search_resp.json.return_value = {"query": {"search": [{"title": "Alan Turing"}]}}
    wiki_summary_resp = MagicMock()
    wiki_summary_resp.json.return_value = {
        "title": "Alan Turing",
        "extract": "English mathematician.",
        "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Alan_Turing"}},
    }
    wiki_calls = iter([wiki_search_resp, wiki_summary_resp])
    wiki_out = search_wikipedia("Alan Turing", get_fn=lambda *a, **k: next(wiki_calls))
    assert "Alan Turing" in wiki_out
    assert "https://en.wikipedia.org/wiki/Alan_Turing" in wiki_out

    arxiv_resp = MagicMock()
    arxiv_resp.text = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/1706.03762</id>
        <published>2017-06-12T00:00:00Z</published>
        <title>Attention Is All You Need</title>
        <summary>Transformer architecture paper.</summary>
        <author><name>Ashish Vaswani</name></author>
      </entry>
    </feed>"""
    arxiv_out = search_arxiv("transformer", get_fn=lambda *a, **k: arxiv_resp)
    assert "Attention Is All You Need" in arxiv_out
    assert "Ashish Vaswani" in arxiv_out

    geo_resp = MagicMock()
    geo_resp.json.return_value = {
        "results": [{"name": "Bengaluru", "country": "India", "latitude": 12.97, "longitude": 77.59}]
    }
    wx_resp = MagicMock()
    wx_resp.json.return_value = {
        "current": {"temperature_2m": 24.5, "apparent_temperature": 25.0, "relative_humidity_2m": 60, "wind_speed_10m": 10.0},
        "daily": {"time": ["2026-12-17"], "temperature_2m_max": [27.0], "temperature_2m_min": [17.0], "precipitation_probability_max": [10]},
    }
    wx_calls = iter([geo_resp, wx_resp])
    wx_out = get_weather("Bengaluru", get_fn=lambda *a, **k: next(wx_calls))
    assert "Bengaluru, India" in wx_out
    assert "24.5°C" in wx_out

    fake_ticker = SimpleNamespace(
        fast_info={"lastPrice": 150.25, "previousClose": 148.0, "currency": "USD", "marketCap": 1000000}
    )
    stock_out = get_stock_info("AAPL", ticker_factory=lambda s: fake_ticker)
    assert "AAPL" in stock_out
    assert "150.25 USD" in stock_out

    gh_resp = MagicMock()
    gh_resp.json.return_value = {
        "items": [
            {
                "full_name": "fastapi/fastapi",
                "stargazers_count": 80000,
                "language": "Python",
                "description": "FastAPI framework",
                "html_url": "https://github.com/fastapi/fastapi",
            }
        ]
    }
    gh_out = search_github_repos("fastapi", get_fn=lambda *a, **k: gh_resp)
    assert "fastapi/fastapi" in gh_out
    assert "https://github.com/fastapi/fastapi" in gh_out


@pytest.mark.integration
def test_live_openrouter_smoke():
    if not os.getenv("OPENROUTER_API_KEY"):
        pytest.skip("OPENROUTER_API_KEY not set")
    result = run_agent("Reply with exactly one word: PONG")
    assert "PONG" in result.reply.upper()
