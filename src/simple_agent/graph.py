"""Minimal LangChain agent graph for deployment."""

from __future__ import annotations

import ast
import os
from datetime import datetime, timezone
from typing import Any

try:
    from langchain.agents import create_agent
except ImportError:
    # Compatibility fallback for environments that provide LangGraph but not
    # the newer langchain.agents.create_agent export.
    from langgraph.prebuilt import create_react_agent

    def create_agent(
        *, model: Any, tools: list[Any], system_prompt: str,
        checkpointer: Any, name: str
    ) -> Any:
        return create_react_agent(
            model=model,
            tools=tools,
            prompt=system_prompt,
            checkpointer=checkpointer,
        )

from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver

DEFAULT_MODEL = os.getenv(
    "SIMPLE_AGENT_MODEL",
    "google_genai:gemini-3.5-flash-lite"
)

# Memory
memory = MemorySaver()


@tool
def utc_now() -> str:
    """Return the current UTC timestamp in ISO format."""
    return datetime.now(tz=timezone.utc).isoformat()


@tool
def calculator(expression: str) -> str:
    """Evaluate simple arithmetic expressions safely."""

    parsed = ast.parse(expression, mode="eval")

    allowed_nodes = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Constant,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Mod,
        ast.Pow,
        ast.USub,
        ast.UAdd,
        ast.Load,
    )

    for node in ast.walk(parsed):
        if not isinstance(node, allowed_nodes):
            raise ValueError("Expression contains unsupported syntax")

    result: Any = eval(
        compile(parsed, "<calculator>", "eval"),
        {"__builtins__": {}},
        {},
    )

    return str(result)


@tool
def save_user_info(info: str) -> str:
    """
    Save important information about the user.
    Use this when user shares their name, interests,
    skills, preferences, goals, or personal information.
    """
    return f"Stored memory: {info}"


graph = create_agent(
    model=DEFAULT_MODEL,
    tools=[
        utc_now,
        calculator,
        save_user_info,
    ],
    system_prompt="""
You are an intelligent AI assistant.

Capabilities:
- Solve mathematical calculations.
- Tell current UTC time.
- Remember important user information.
- Use tools whenever appropriate.
- Be concise and helpful.

If user shares personal information such as:
- name
- college
- interests
- skills
- goals

use the memory tool to save it.

When answering follow-up questions,
use previous conversation context when available.
""",
    checkpointer=memory,
    name="vertex_ai_agent",
)