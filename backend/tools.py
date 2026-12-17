"""Reusable tools that the LLM agent can invoke safely."""

from __future__ import annotations

import ast
import operator
from pathlib import Path
from typing import Any, Dict, List

from backend.config_loader import PROJECT_ROOT

ALLOWED_KNOWLEDGE_SUFFIXES = {".md", ".yaml", ".yml"}

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_ast_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent magnitude too large (max 1000).")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_ast_node(node.operand))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def calculate(expression: str) -> str:
    """Safely evaluate basic arithmetic expressions without Python eval()."""
    if not expression or len(expression) > 200:
        return "Error: Expression must be between 1 and 200 characters."
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _eval_ast_node(tree)
        return str(result)
    except Exception as exc:
        return f"Error calculating '{expression}': {exc}"


def list_knowledge_files(knowledge_dir: Path | None = None) -> str:
    """List reusable .md and .yaml files inside the knowledge directory."""
    root = (knowledge_dir or (PROJECT_ROOT / "knowledge")).resolve()
    if not root.exists():
        return "No knowledge directory found."
    files = sorted(
        p.name
        for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in ALLOWED_KNOWLEDGE_SUFFIXES
    )
    if not files:
        return "No .md or .yaml files found in knowledge directory."
    return "Available knowledge files:\n" + "\n".join(f"- {name}" for name in files)


def read_knowledge_file(filename: str, knowledge_dir: Path | None = None) -> str:
    """Read a reusable .md or .yaml file from the knowledge directory safely."""
    root = (knowledge_dir or (PROJECT_ROOT / "knowledge")).resolve()
    target = (root / filename).resolve()

    if not target.is_relative_to(root):
        return "Error: Access denied outside the knowledge directory."
    if target.suffix.lower() not in ALLOWED_KNOWLEDGE_SUFFIXES:
        return "Error: Only .md, .yaml, and .yml files can be read."
    if not target.is_file():
        return f"Error: File '{filename}' was not found in knowledge directory."

    return target.read_text(encoding="utf-8")


ALL_TOOL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "list_knowledge_files": {
        "type": "function",
        "function": {
            "name": "list_knowledge_files",
            "description": "List available reusable Markdown (.md) and YAML (.yaml) files in the knowledge directory.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    "read_knowledge_file": {
        "type": "function",
        "function": {
            "name": "read_knowledge_file",
            "description": "Read the contents of a reusable .md or .yaml file from the knowledge directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "Name of the file in knowledge/, e.g. 'app_guide.md' or 'prompt_templates.yaml'.",
                    }
                },
                "required": ["filename"],
            },
        },
    },
    "calculate": {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Safely evaluate a basic arithmetic expression (e.g. '(50 * 30) / 2').",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression using +, -, *, /, //, %, ** and numbers.",
                    }
                },
                "required": ["expression"],
            },
        },
    },
}


def get_enabled_tool_schemas(enabled_names: List[str]) -> List[Dict[str, Any]]:
    """Return OpenAI tool schemas for all enabled tools."""
    return [ALL_TOOL_SCHEMAS[name] for name in enabled_names if name in ALL_TOOL_SCHEMAS]


def execute_tool(
    name: str,
    arguments: Dict[str, Any],
    enabled_names: List[str],
    knowledge_dir: Path | None = None,
) -> str:
    """Execute an enabled tool by name with JSON arguments."""
    if name not in enabled_names:
        return f"Error: Tool '{name}' is not enabled."
    if name == "list_knowledge_files":
        return list_knowledge_files(knowledge_dir=knowledge_dir)
    if name == "read_knowledge_file":
        return read_knowledge_file(
            filename=str(arguments.get("filename", "")),
            knowledge_dir=knowledge_dir,
        )
    if name == "calculate":
        return calculate(expression=str(arguments.get("expression", "")))
    return f"Error: Unknown tool '{name}'."
