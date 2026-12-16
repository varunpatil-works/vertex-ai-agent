"""Minimal LangChain agent graph for deployment."""

from __future__ import annotations

import ast
import importlib
import os
from datetime import datetime, timezone
from typing import Any

try:
    create_agent = importlib.import_module("langchain.agents").create_agent
except (ImportError, AttributeError):
    # Compatibility fallback for environments that provide LangGraph but not
    # the newer langchain.agents.create_agent export.
    create_react_agent = importlib.import_module(
        "langgraph.prebuilt"
    ).create_react_agent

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

try:
    tool = importlib.import_module("langchain_core.tools").tool
except (ImportError, AttributeError):
    tool = importlib.import_module("langchain.tools").tool

try:
    MemorySaver = importlib.import_module(
        "langgraph.checkpoint.memory"
    ).MemorySaver
except (ImportError, AttributeError):
    MemorySaver = importlib.import_module(
        "langgraph_checkpoint.memory"
    ).MemorySaver

from .memory import save_memory
from .memory import get_memory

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
    """

    save_memory(
        "user_info",
        info
    )

    return f"Stored memory: {info}"

@tool
def store_memory(
    key: str,
    value: str
) -> str:
    """
    Store information permanently.
    """

    save_memory(
        key,
        value
    )

    return (
        f"Stored memory: "
        f"{key} = {value}"
    )


@tool
def recall_memory(
    key: str
) -> str:
    """
    Recall information from memory.
    """

    value = get_memory(
        key
    )

    if value:
        return (
            f"{key}: {value}"
        )

    return (
        f"No memory found for {key}"
    )


@tool
def view_all_memories() -> str:
    """
    Return all stored memories.
    """

    from .memory import all_memories

    return str(
        all_memories()
    )


graph = create_agent(
    model=DEFAULT_MODEL,
    tools=[
        utc_now,
        calculator,
        save_user_info,
        store_memory,
        recall_memory,
        view_all_memories,
    ],
    system_prompt="""
You are an intelligent AI assistant.

Capabilities:
- Solve mathematical calculations.
- Tell current UTC time.
- Remember important user information.
- Use tools whenever appropriate.
- Be concise and helpful.

If the user shares any personal information, automatically store it.

Examples:

"My name is Varun"
→ save name

"I study at MVJ College"
→ save college

"My favorite language is Python"
→ save favorite_language

"I want to become an AI Engineer"
→ save goal

Use store_memory whenever information may be useful later.

When answering follow-up questions,
use previous conversation context when available.
""",
    checkpointer=memory,
    name="vertex_ai_agent",
)