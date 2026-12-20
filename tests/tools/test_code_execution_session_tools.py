"""execute_code scripts call any tool their session may call, with the calling agent's authority.

``call_tool(name, **args)`` reaches the session's whole grant (minus SANDBOX_EXCLUDED_TOOLS), not
only the typed stubs; inside an agent turn each call runs through that agent (inline agent tools,
memory-provider and context-engine tools), and a narrowed session reaches only its own tools. With
no caller grant the ambient tool list still selects typed stubs only; a session holding
``tool_call`` reaches bridge-only names (hosted connectors, parked MCP tools) through the bridge's
own session scope.
"""

import json
from unittest.mock import MagicMock, patch

import pytest

from agent.tool_caller import bound_calling_agent
from run_agent import AIAgent
from tools import calls, connectors, message_agent_tool, schemas
from tools.code_execution_tool import SANDBOX_ALLOWED_TOOLS, _callable_tools_for, execute_code
from tools.code_kernel import _KERNELS, shutdown_all_kernels
from tools.mcp import manager


@pytest.fixture(autouse=True)
def _local_kernels(monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    shutdown_all_kernels()
    with patch("tools.code_execution_tool._load_config", return_value={"mode": "strict", "timeout": 30}):
        yield
    shutdown_all_kernels()


class _Agent:
    """The seams ``agent.tool_caller.invoke_as_caller`` uses on a live AIAgent."""

    def __init__(self, replies=None, engine=None):
        self.calls = []
        self._replies = replies or {}
        self.context_compressor = engine
        self._context_engine_tool_names = set(getattr(engine, "names", ()))

    def _invoke_tool(self, name, args, task_id):
        self.calls.append((name, args, task_id))
        return self._replies.get(name, json.dumps({"ok": True, "tool": name}))


class _Engine:
    names = ("lcm_grep",)

    def __init__(self):
        self.calls = []

    def handle_tool_call(self, name, args, **kwargs):
        self.calls.append((name, args, kwargs))
        return json.dumps({"engine": name})


def _run(code, enabled_tools, agent=None):
    if agent is None:
        return json.loads(execute_code(code, task_id="session-tools", enabled_tools=enabled_tools))
    with bound_calling_agent(agent):
        return json.loads(execute_code(code, task_id="session-tools", enabled_tools=enabled_tools))


def test_agent_bound_tool_gets_file_content_through_the_calling_agent(tmp_path):
    brief = tmp_path / "brief.md"
    brief.write_text("a multi-KB brief\n" * 200, encoding="utf-8")
    agent = _Agent()
    result = _run(
        "from pathlib import Path\nfrom hermes_tools import call_tool\n"
        f"r = call_tool('delegate_task', goal=Path({str(brief)!r}).read_text())\nprint(r['tool'])",
        ["terminal", "delegate_task"], agent)
    assert result["status"] == "success", result
    assert result["output"].strip() == "delegate_task"
    assert agent.calls == [("delegate_task", {"goal": brief.read_text(encoding="utf-8")}, "session-tools")]


def test_narrowed_session_reaches_only_its_own_grant():
    agent = _Agent()
    code = ("from hermes_tools import call_tool\n"
            "for name in ('delegate_task', 'memory', 'execute_code', 'clarify', 'tool_call'):\n"
            "    print(name, 'error' in call_tool(name))\n")
    # Leaf-like grant: no delegate_task/memory; execute_code/clarify/tool_call excluded even when granted.
    result = _run(code, ["terminal", "read_file", "execute_code", "clarify", "tool_call"], agent)
    assert result["status"] == "success", result
    assert all(line.endswith("True") for line in result["output"].strip().splitlines()), result["output"]
    assert agent.calls == []


def test_empty_grant_denies_every_call():
    agent = _Agent()
    result = _run("from hermes_tools import call_tool\nprint(call_tool('memory', action='add'))", [], agent)
    assert "not available" in result["output"]
    assert agent.calls == []


def test_kernel_survives_a_grant_change_and_follows_the_new_grant():
    agent = _Agent()
    first = _run("from hermes_tools import call_tool\nx = 41\nprint('error' in call_tool('memory'))",
                 ["terminal"], agent)
    assert first["output"].strip() == "True" and agent.calls == []
    # Next turn the session gained memory (e.g. a toolset change): same kernel, state intact.
    second = _run("print(x + 1, call_tool('memory', action='add')['tool'])", ["terminal", "memory"], agent)
    assert second["status"] == "success", second
    assert second["output"].strip() == "42 memory"
    assert len(_KERNELS) == 1
    assert [c[0] for c in agent.calls] == ["memory"]


def test_non_json_and_multimodal_results_reach_the_script_as_text():
    envelope = {"_multimodal": True, "text_summary": "a cat on a mat",
                "content": [{"type": "text", "text": "a cat"},
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}
    agent = _Agent(replies={"vision_analyze": envelope, "hy_search": "line one\nline two\n{not json"})
    result = _run(
        "from hermes_tools import call_tool\n"
        "print(repr(call_tool('vision_analyze', image_url='x')))\n"
        "print(repr(call_tool('hy_search', query='q')))\n"
        "print(call_tool('memory')['tool'])\n",  # the line protocol stays in step after both
        ["vision_analyze", "hy_search", "memory"], agent)
    assert result["status"] == "success", result
    assert result["output"].strip().splitlines() == [
        "'a cat on a mat'", "'line one\\nline two\\n{not json'", "memory"]


def test_context_engine_tools_go_to_the_engine():
    engine = _Engine()
    agent = _Agent(engine=engine)
    result = _run("from hermes_tools import call_tool\nprint(call_tool('lcm_grep', pattern='p')['engine'])",
                  ["lcm_grep"], agent)
    assert result["output"].strip() == "lcm_grep"
    assert engine.calls == [("lcm_grep", {"pattern": "p"}, {})] and agent.calls == []


def test_without_an_agent_call_tool_dispatches_through_the_registry(tmp_path):
    (tmp_path / "needle.txt").write_text("haystack needle\n", encoding="utf-8")
    result = _run(
        "from hermes_tools import call_tool\n"
        f"r = call_tool('search_files', pattern='needle', path={str(tmp_path)!r})\n"
        "print(r['total_count'])\n"
        "print('error' in call_tool('memory', action='add'))\n",
        ["search_files", "memory"])
    assert result["status"] == "success", result
    assert result["output"].strip().splitlines() == ["1", "True"]


def test_callable_tools_tri_state():
    assert _callable_tools_for(None) == SANDBOX_ALLOWED_TOOLS
    assert _callable_tools_for([]) == frozenset()
    assert _callable_tools_for(["memory", "execute_code", "mcp__srv__q"]) == {"memory", "mcp__srv__q"}


def test_call_tool_accepts_a_tool_argument_named_name():
    agent = _Agent()
    result = _run("from hermes_tools import call_tool\nprint(call_tool('memory', name='n')['ok'])",
                  ["memory"], agent)
    assert result["output"].strip() == "True"
    assert agent.calls[0][1] == {"name": "n"}


# ── real dispatch: handle_function_call, a live AIAgent and its invoke_tool ─────────────────

_PROBE = ("from hermes_tools import call_tool\n"
          "for name in NAMES:\n"
          "    r = call_tool(name)\n"
          "    print(name, json.dumps(r))\n")


def _probe(names):
    return "import json\nNAMES = " + repr(list(names)) + "\n" + _PROBE


def _lines(result):
    assert result["status"] == "success", result
    return dict(line.split(" ", 1) for line in result["output"].strip().splitlines())


def test_ambient_tool_list_never_widens_call_tool(monkeypatch):
    """No caller grant: the process-global tool list picks typed stubs only, as it always did."""
    monkeypatch.setattr(schemas, "_last_resolved_tool_names", ["read_file", "skill_manage"])
    out = _lines(json.loads(calls.handle_function_call(
        "execute_code", {"code": _probe(["skill_manage", "write_file"])}, task_id="session-tools",
        enabled_toolsets=["file"])))
    assert all("not available in execute_code" in out[n] for n in ("skill_manage", "write_file")), out
    assert "read_file" in out["write_file"]  # the one ambient name that is a typed stub
    # An explicit grant is still the session's own: empty denies, a list is exact.
    out = _lines(json.loads(calls.handle_function_call(
        "execute_code", {"code": _probe(["read_file"])}, task_id="session-tools", enabled_tools=[])))
    assert "not available in execute_code" in out["read_file"]


def _live_agent(toolsets, names):
    """A real AIAgent built over ``names`` under ``toolsets``; returns it and its execute_code grant
    (its tools plus the ``tool_call`` bridge Tool Search assembly would add)."""
    defs = [{"type": "function", "function": {"name": n, "description": n,
                                              "parameters": {"type": "object", "properties": {}}}}
            for n in names]
    with (patch("tools.schemas.get_tool_definitions", return_value=defs),
          patch("tools.schemas.check_toolset_requirements", return_value={}),
          patch("agent.process_bootstrap.OpenAI")):
        agent = AIAgent(api_key="k", base_url="https://openrouter.ai/api/v1", model="test/model",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=toolsets)
    agent.client = MagicMock()
    return agent, sorted(agent.valid_tool_names | {"tool_call"})


def test_connector_tools_go_through_the_sessions_bridge_scope(monkeypatch):
    seen = []
    monkeypatch.setattr(connectors, "dispatch_connector_call", lambda name, args, *a, **k: (
        seen.append(name) or json.dumps({"response": {"labels": ["inbox"]}})))
    gmail = "connectors__gmail__LIST_LABELS"
    allowed, grant = _live_agent(["connections", "file"], ["manage_connections", "read_file"])
    out = _lines(_run(_probe([gmail]), grant, allowed))
    assert json.loads(out[gmail])["results"][0]["response"] == {"labels": ["inbox"]}
    assert seen == [gmail]

    # tool_call granted but connectors out of this session's scope: the bridge refuses.
    scoped_out, scoped_grant = _live_agent(["file"], ["read_file"])
    out = _lines(_run(_probe([gmail]), scoped_grant, scoped_out))
    assert "Connectors are not available" in out[gmail]
    # No tool_call in the grant: the script cannot reach the bridge at all.
    out = _lines(_run(_probe([gmail]), ["manage_connections", "read_file"], allowed))
    assert "not available in execute_code" in out[gmail]
    # The batch sentinel is not a callable name.
    out = _lines(_run(_probe(["connectors__execute"]), grant, allowed))
    assert "not available in execute_code" in out["connectors__execute"]
    assert seen == [gmail]


def test_parked_mcp_tools_go_through_the_sessions_bridge_scope(monkeypatch):
    revived = []
    monkeypatch.setattr(manager, "lookup_parked_mcp_tool", lambda name: "srv" if name == "mcp__srv__q" else None)
    monkeypatch.setattr(manager, "try_revive_parked_tool",
                        lambda name, **kw: revived.append(name) or "srv is waking up")
    allowed, grant = _live_agent(["mcp-srv", "file"], ["read_file"])
    out = _lines(_run(_probe(["mcp__srv__q"]), grant, allowed))
    assert "srv is waking up" in out["mcp__srv__q"] and revived == ["mcp__srv__q"]

    scoped_out, scoped_grant = _live_agent(["file"], ["read_file"])
    out = _lines(_run(_probe(["mcp__srv__q"]), scoped_grant, scoped_out))
    assert "not available in this session" in out["mcp__srv__q"] and revived == ["mcp__srv__q"]


def test_without_an_agent_script_calls_keep_the_callers_toolset_scope(monkeypatch):
    """No calling agent: the toolsets the caller passed to handle_function_call still bound what
    the script reaches through the bridge, exactly as they bound the caller's own calls."""
    seen, revived = [], []
    monkeypatch.setattr(connectors, "dispatch_connector_call", lambda name, args, *a, **k: (
        seen.append(name) or json.dumps({"response": {"labels": ["inbox"]}})))
    monkeypatch.setattr(manager, "lookup_parked_mcp_tool", lambda name: "srv" if name == "mcp__srv__q" else None)
    monkeypatch.setattr(manager, "try_revive_parked_tool",
                        lambda name, **kw: revived.append(name) or "srv is waking up")
    gmail = "connectors__gmail__LIST_LABELS"

    def run(toolsets):
        direct = json.loads(calls.handle_function_call(
            "tool_call", {"calls": [{"name": gmail, "arguments": {}}]}, task_id="session-tools",
            enabled_tools=["execute_code", "tool_call"], enabled_toolsets=toolsets))
        script = _lines(json.loads(calls.handle_function_call(
            "execute_code", {"code": _probe([gmail, "mcp__srv__q"])}, task_id="session-tools",
            enabled_tools=["execute_code", "tool_call"], enabled_toolsets=toolsets)))
        return direct, script

    direct, script = run(["file"])
    assert "error" in direct
    assert "Connectors are not available" in script[gmail]
    assert "not available in this session" in script["mcp__srv__q"]
    assert seen == [] and revived == []

    direct, script = run(["connections", "mcp-srv", "file"])
    assert json.loads(script[gmail])["results"][0]["response"] == {"labels": ["inbox"]}
    assert "srv is waking up" in script["mcp__srv__q"]
    assert seen == [gmail, gmail] and revived == ["mcp__srv__q"]


def test_authorized_message_agent_runs_its_inline_tool_for_the_calling_agent(monkeypatch):
    sent = []
    monkeypatch.setattr(message_agent_tool, "message_agent_tool", lambda **kw: (
        sent.append(kw) or json.dumps({"status": "queued", "delivery_id": "d1"})))
    agent, _ = _live_agent(["file"], ["read_file"])
    agent.valid_tool_names.add("message_agent")  # what ensure_message_agent_tool does in an authorized Bot Chat
    result = _run("from hermes_tools import call_tool\n"
                  "print(call_tool('message_agent', target='researcher', message='hi')['status'])",
                  sorted(agent.valid_tool_names), agent)
    assert result["output"].strip() == "queued", result
    assert len(sent) == 1 and sent[0]["agent"] is agent
    assert (sent[0]["target"], sent[0]["message"]) == ("researcher", "hi")
