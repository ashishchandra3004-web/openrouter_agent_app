"""Tool-calling agent loop driven by YAML config and Markdown prompts."""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, Iterator, List, Optional

from pydantic import BaseModel, Field

from backend.config_loader import PROJECT_ROOT, AppConfig, load_config, load_system_prompt
from backend.llm import chat_completion, stream_chat_completion
from backend.tools import execute_tool, get_enabled_tool_schemas


class ToolTraceEntry(BaseModel):
    step: int
    tool: str
    arguments: Dict[str, Any]
    result: str


class AgentResponse(BaseModel):
    reply: str
    model_used: str
    steps: int
    tool_trace: List[ToolTraceEntry] = Field(default_factory=list)


def _parse_tool_arguments(raw_args: str | Dict[str, Any] | None) -> Dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if not raw_args:
        return {}
    try:
        parsed = json.loads(raw_args)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _prepare_agent_context(
    user_message: str,
    history: Optional[List[Dict[str, str]]],
    config: Optional[AppConfig],
    enable_tools: Optional[bool] = None,
) -> tuple[AppConfig, Any, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load config, system prompt, tools, and initial conversation messages."""
    cfg = config or load_config()
    system_prompt = load_system_prompt(cfg)
    knowledge_dir = (PROJECT_ROOT / cfg.agent.knowledge_dir).resolve()
    use_tools = True if enable_tools is None else enable_tools
    tool_schemas = get_enabled_tool_schemas(cfg.tools.enabled) if use_tools else []

    messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_message})
    return cfg, knowledge_dir, tool_schemas, messages


def run_agent(
    user_message: str,
    history: Optional[List[Dict[str, str]]] = None,
    model_override: Optional[str] = None,
    enable_tools: Optional[bool] = None,
    config: Optional[AppConfig] = None,
    chat_fn: Callable[..., tuple[Any, str]] = chat_completion,
) -> AgentResponse:
    """Execute the multi-step tool-calling agent loop."""
    cfg, knowledge_dir, tool_schemas, messages = _prepare_agent_context(
        user_message=user_message,
        history=history,
        config=config,
        enable_tools=enable_tools,
    )

    tool_trace: List[ToolTraceEntry] = []
    model_used = model_override or cfg.llm.default_model

    for step in range(1, cfg.agent.max_steps + 1):
        response, model_used = chat_fn(
            messages=messages,
            llm_config=cfg.llm,
            tools=tool_schemas or None,
            model_override=model_override,
        )
        assistant_msg = response.choices[0].message
        tool_calls = getattr(assistant_msg, "tool_calls", None) or []

        if not tool_calls:
            return AgentResponse(
                reply=assistant_msg.content or "",
                model_used=model_used,
                steps=step,
                tool_trace=tool_trace,
            )

        messages.append(
            {
                "role": "assistant",
                "content": assistant_msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments or "{}",
                        },
                    }
                    for tc in tool_calls
                ],
            }
        )

        for tc in tool_calls:
            args = _parse_tool_arguments(tc.function.arguments)
            result = execute_tool(
                name=tc.function.name,
                arguments=args,
                enabled_names=cfg.tools.enabled,
                knowledge_dir=knowledge_dir,
            )
            tool_trace.append(
                ToolTraceEntry(
                    step=step,
                    tool=tc.function.name,
                    arguments=args,
                    result=result,
                )
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                }
            )

    return AgentResponse(
        reply="I reached the maximum number of tool steps without a final answer. Please narrow your question.",
        model_used=model_used,
        steps=cfg.agent.max_steps,
        tool_trace=tool_trace,
    )


def _accumulate_stream_tool_calls(
    delta_tool_calls: List[Any],
    pending: Dict[int, Dict[str, str]],
) -> None:
    """Merge streamed tool-call delta fragments by index."""
    for tc in delta_tool_calls:
        idx = getattr(tc, "index", 0) or 0
        slot = pending.setdefault(idx, {"id": f"call_{idx}", "name": "", "arguments": ""})
        if getattr(tc, "id", None):
            slot["id"] = tc.id
        fn = getattr(tc, "function", None)
        if fn:
            if getattr(fn, "name", None):
                slot["name"] += fn.name
            if getattr(fn, "arguments", None):
                slot["arguments"] += fn.arguments


def stream_agent(
    user_message: str,
    history: Optional[List[Dict[str, str]]] = None,
    model_override: Optional[str] = None,
    enable_tools: Optional[bool] = None,
    config: Optional[AppConfig] = None,
    stream_fn: Callable[..., tuple[Any, str]] = stream_chat_completion,
) -> Iterator[Dict[str, Any]]:
    """Execute the agent loop while yielding token, tool, and completion events."""
    cfg, knowledge_dir, tool_schemas, messages = _prepare_agent_context(
        user_message=user_message,
        history=history,
        config=config,
        enable_tools=enable_tools,
    )

    tool_trace: List[ToolTraceEntry] = []
    model_used = model_override or cfg.llm.default_model

    for step in range(1, cfg.agent.max_steps + 1):
        stream, model_used = stream_fn(
            messages=messages,
            llm_config=cfg.llm,
            tools=tool_schemas or None,
            model_override=model_override,
        )

        text_parts: List[str] = []
        pending_calls: Dict[int, Dict[str, str]] = {}

        for chunk in stream:
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            delta = choices[0].delta
            content = getattr(delta, "content", None)
            if content:
                text_parts.append(content)
                yield {"type": "token", "content": content}

            delta_calls = getattr(delta, "tool_calls", None) or []
            if delta_calls:
                _accumulate_stream_tool_calls(delta_calls, pending_calls)

        if not pending_calls:
            yield {
                "type": "done",
                "model_used": model_used,
                "steps": step,
                "tool_trace": [t.model_dump() for t in tool_trace],
            }
            return

        ordered_calls = [pending_calls[idx] for idx in sorted(pending_calls)]
        messages.append(
            {
                "role": "assistant",
                "content": "".join(text_parts),
                "tool_calls": [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": tc["arguments"] or "{}",
                        },
                    }
                    for tc in ordered_calls
                ],
            }
        )

        for tc in ordered_calls:
            args = _parse_tool_arguments(tc["arguments"])
            result = execute_tool(
                name=tc["name"],
                arguments=args,
                enabled_names=cfg.tools.enabled,
                knowledge_dir=knowledge_dir,
            )
            entry = ToolTraceEntry(
                step=step,
                tool=tc["name"],
                arguments=args,
                result=result,
            )
            tool_trace.append(entry)
            yield {"type": "tool", "entry": entry.model_dump()}
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": result,
                }
            )

    fallback = "I reached the maximum number of tool steps without a final answer. Please narrow your question."
    yield {"type": "token", "content": fallback}
    yield {
        "type": "done",
        "model_used": model_used,
        "steps": cfg.agent.max_steps,
        "tool_trace": [t.model_dump() for t in tool_trace],
    }
