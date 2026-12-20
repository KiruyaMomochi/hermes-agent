"""The agent whose tool call is running, for calls that tool makes on the agent's behalf.

The turn loop binds the calling agent around each tool dispatch
(``agent.tool_executor._dispatch_authorized_once``, both executor paths). An ``execute_code``
script's tool calls arrive on the sandbox RPC thread, which carries that binding in the cell's
captured context: ``invoke_as_caller`` runs each one with the agent's own authority (its inline
tools, memory-provider and context-engine tools, and its tool grant for the registry), and
``agent.session_worktrees`` records it for that agent. Direct callers with no agent (tests, embeds)
see ``None`` and keep plain registry dispatch.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator, Optional

from agent.inline_tool_executors import is_context_engine_tool
from tools.context import hosted_tool_refusal
from tools.registry import tool_error

_calling_agent: ContextVar[Any] = ContextVar("calling_agent", default=None)


@contextmanager
def bound_calling_agent(agent: Any) -> Iterator[None]:
    """Bind *agent* as the caller of the tool dispatched in this block (and of the calls it makes)."""
    token = _calling_agent.set(agent)
    try:
        yield
    finally:
        _calling_agent.reset(token)


def calling_agent() -> Optional[Any]:
    """The agent whose tool call is running on this context, or None outside an agent turn."""
    return _calling_agent.get()


def invoke_as_caller(agent: Any, tool_name: str, tool_args: dict, task_id: str) -> Any:
    """Run one call a running tool makes for *agent* the way the agent's concurrent path runs a
    call (``invoke_tool``: hooks, inline agent tools, memory-provider tools, then the registry under
    the session's tool grant). Context-engine tools, which only the sequential path serves, go to
    the engine without live history: a script has none."""
    if refusal := hosted_tool_refusal(tool_name):
        return tool_error(refusal)
    if is_context_engine_tool(agent, tool_name):
        return agent.context_compressor.handle_tool_call(tool_name, tool_args)
    return agent._invoke_tool(tool_name, tool_args, task_id)
