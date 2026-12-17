"""Simple Streamlit chat UI connected to the FastAPI OpenRouter agent backend."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterator, List

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="OpenRouter Free Agent", page_icon="🤖")
st.title("OpenRouter Free Agent")
st.caption("Python (FastAPI + Streamlit) + Reusable YAML/Markdown Config & Knowledge")


def fetch_backend_config() -> Dict[str, Any]:
    try:
        resp = requests.get(f"{BACKEND_URL}/config", timeout=5)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return {}


def fetch_free_models(refresh: bool = False) -> List[Dict[str, Any]]:
    fallback = [
        {
            "id": "openrouter/free",
            "name": "OpenRouter Free Auto-Router",
            "supports_tools": True,
        }
    ]
    try:
        resp = requests.get(
            f"{BACKEND_URL}/models/free",
            params={"refresh": str(refresh).lower()},
            timeout=10,
        )
        resp.raise_for_status()
        models = resp.json()
        return models or fallback
    except Exception:
        return fallback


if "free_models" not in st.session_state:
    st.session_state.free_models = fetch_free_models()

with st.sidebar:
    st.header("Model & Tools")
    cfg = fetch_backend_config()
    default_model = cfg.get("llm", {}).get("default_model", "openrouter/free")
    enabled_tools = cfg.get("tools", {}).get("enabled", [])

    if st.button("Refresh Free Models"):
        st.session_state.free_models = fetch_free_models(refresh=True)

    free_models: List[Dict[str, Any]] = st.session_state.free_models
    model_ids = [m["id"] for m in free_models]
    model_lookup = {m["id"]: m for m in free_models}
    default_index = model_ids.index(default_model) if default_model in model_ids else 0

    def _format_model(model_id: str) -> str:
        info = model_lookup[model_id]
        tag = "Tools" if info.get("supports_tools") else "Chat only"
        return f"{info['name']} [{tag}]"

    selected_model_id = st.selectbox(
        "Choose a free model",
        options=model_ids,
        index=default_index,
        format_func=_format_model,
    )

    custom_model = st.text_input(
        "Or enter custom model ID (optional)",
        value="",
        placeholder="e.g. meta-llama/llama-3.3-70b-instruct:free",
    )
    active_model_id = custom_model.strip() or selected_model_id
    st.caption(f"Selected ID: `{active_model_id}`")

    selected_supports_tools = bool(model_lookup[selected_model_id].get("supports_tools", True))
    if st.session_state.get("last_selected_model") != selected_model_id:
        st.session_state.last_selected_model = selected_model_id
        st.session_state.enable_tools = selected_supports_tools

    enable_tools = st.checkbox(
        "Enable agent tools",
        key="enable_tools",
        help="Auto-disabled for models that do not advertise tool calling.",
    )
    if enable_tools and enabled_tools:
        st.caption("Tools: " + ", ".join(f"`{t}`" for t in enabled_tools))

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("model_used"):
            st.caption(f"Model: `{msg['model_used']}`")
        if msg.get("tool_trace"):
            with st.expander("Tool Trace"):
                st.json(msg["tool_trace"])

if prompt := st.chat_input("Ask something (try: 'Check app_guide.md and calculate 50 * 30')"):
    history_payload: List[Dict[str, str]] = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status_placeholder = st.empty()
        status_placeholder.caption(f"Connecting to `{active_model_id}`...")
        tool_trace: List[Dict[str, Any]] = []
        meta: Dict[str, Any] = {"model_used": active_model_id}

        try:
            payload = {
                "message": prompt,
                "history": history_payload,
                "model_override": active_model_id,
                "enable_tools": enable_tools,
            }

            with requests.post(
                f"{BACKEND_URL}/chat/stream",
                json=payload,
                stream=True,
                timeout=90,
            ) as resp:
                resp.raise_for_status()

                def token_stream() -> Iterator[str]:
                    got_token = False
                    for raw_line in resp.iter_lines(decode_unicode=True):
                        if not raw_line or not raw_line.startswith("data: "):
                            continue
                        event = json.loads(raw_line[6:])
                        event_type = event.get("type")

                        if event_type == "tool":
                            entry = event.get("entry", {})
                            tool_trace.append(entry)
                            status_placeholder.caption(
                                f"Running tool: `{entry.get('tool', 'unknown')}`..."
                            )
                        elif event_type == "token":
                            if not got_token:
                                status_placeholder.empty()
                                got_token = True
                            yield event["content"]
                        elif event_type == "error":
                            raise RuntimeError(event.get("detail", "Unknown streaming error"))
                        elif event_type == "done":
                            if "tool_trace" in event:
                                tool_trace[:] = event["tool_trace"]
                            if event.get("model_used"):
                                meta["model_used"] = event["model_used"]

                streamed = st.write_stream(token_stream())
                status_placeholder.empty()

            reply = streamed if isinstance(streamed, str) else "".join(str(x) for x in streamed)
            st.caption(f"Model: `{meta['model_used']}`")
            if tool_trace:
                with st.expander("Tool Trace"):
                    st.json(tool_trace)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": reply,
                    "model_used": meta["model_used"],
                    "tool_trace": tool_trace,
                }
            )
        except (requests.RequestException, RuntimeError, ValueError) as exc:
            status_placeholder.empty()
            st.error(f"Backend error: {exc}")
