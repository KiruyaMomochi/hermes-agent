"""Tool-scoped recall and exact search windows through the public entry point."""
import json

import pytest

from persistence.conversation.search import SearchSort
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.session_search_tool import SESSION_SEARCH_SCHEMA, session_search


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_AGY_DIRS", str(tmp_path / "no-agy"))
    with open_persistence(profile_scope(home=tmp_path), eager=True) as handle:
        yield handle


def call(name, arguments, cid="target"):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": arguments}}


def search(store, **kwargs):
    result = json.loads(session_search(persistence=store, **kwargs))
    assert result["success"], result
    return result


def test_tool_filter_matches_arguments_of_the_named_call_only(store):
    seed_session(store, "chat", "cli", title="zellij")
    seed_messages(store, "chat", {"role": "user", "content": "zellij " * 1000})
    seed_session(store, "wrong", "cli")
    seed_messages(store, "wrong", {"role": "assistant", "content": "zellij", "tool_calls": [
        call("terminal", {"command": "pwd"}), call("write_file", {"path": "zellij"}, "other")]})
    seed_session(store, "right", "cli")
    ids = seed_messages(store, "right",
        {"role": "assistant", "content": "Checking the running sessions", "tool_calls": [
            call("terminal", json.dumps({"command": "zellij list-sessions"}))]},
        {"role": "tool", "tool_name": "terminal", "tool_call_id": "target", "content": "exit_code: 0"})
    result = search(store, query="zellij", tool_name="terminal")
    assert [r["session_id"] for r in result["results"]] == ["right"]
    entry = result["results"][0]
    assert entry["match_message_id"] == ids[0]
    assert "zellij list-sessions" in json.dumps(entry["messages"])
    assert "exit_code: 0" in json.dumps(entry["messages"])
    assert "bookend_start" not in entry and "bookend_end" not in entry


def test_parallel_results_are_included_only_for_implicit_window(store):
    seed_session(store, "parallel", "cli")
    ids = seed_messages(store, "parallel",
        {"role": "user", "content": "Check the command"},
        {"role": "assistant", "content": "Inspecting", "tool_calls": [
            call("read_file", {"path": "first"}, "a"), call("read_file", {"path": "second"}, "b"),
            call("terminal", {"command": "zellij list-sessions"})]},
        {"role": "tool", "tool_name": "read_file", "tool_call_id": "a", "content": "first"},
        {"role": "tool", "tool_name": "read_file", "tool_call_id": "b", "content": "second"},
        {"role": "tool", "tool_name": "terminal", "tool_call_id": "target", "content": "exit_code: 1; not running"})
    entry = search(store, query="zellij", tool_name="terminal")["results"][0]
    assert [m["id"] for m in entry["messages"]] == ids[:3]
    assert [m["id"] for m in entry["tool_results"]] == [ids[-1]]
    anchor = next(m for m in entry["messages"] if m["id"] == ids[1])
    assert [c["function"]["name"] for c in anchor["tool_calls"]] == ["terminal"]
    for window in (0, 1, 2, 20):
        entry = search(store, session_id="parallel", tool_name="terminal", window=window)["results"][0]
        assert "tool_results" not in entry
        assert [m["id"] for m in entry["messages"]] == ids[max(0, 1-window):2+window]


@pytest.mark.parametrize("arguments", [{"path": "/home/example/夜櫻.md"}, json.dumps({"path": "/home/example/夜櫻.md"}, ensure_ascii=False)])
def test_tool_names_empty_query_paths_and_cjk(store, arguments):
    seed_session(store, "files", "cli")
    ids = seed_messages(store, "files",
        {"role": "assistant", "tool_calls": [call("write_file", arguments)]},
        {"role": "assistant", "tool_calls": [call("patch", {"path": "other"})]})
    result = search(store, tool_name=" write_file,patch,write_file ", session_id="files", window=0)
    assert [r["match_message_id"] for r in result["results"]] == list(reversed(ids))
    for query in ("夜櫻", "/home/example/夜櫻.md", "夜櫻 NOT absent", '"夜櫻.md" OR absent'):
        result = search(store, tool_name="write_file", query=query, window=0)
        assert [r["match_message_id"] for r in result["results"]] == ids[:1]
    assert search(store, tool_name="terminal")["count"] == 0


def test_output_search_reads_full_body_only_when_requested(store):
    seed_session(store, "output", "cli")
    ids = seed_messages(store, "output",
        {"role": "assistant", "tool_calls": [call("terminal", {"command": "false"})]},
        {"role": "tool", "tool_name": "terminal", "tool_call_id": "target", "content": "x" * 9000 + "deepfailure"},
        {"role": "tool", "tool_name": "patch", "tool_call_id": "other", "content": "deepfailure"})
    assert search(store, query="deepfailure", tool_name="terminal")["count"] == 0
    entry = search(store, query="deepfailure", tool_name="terminal", role_filter="tool", window=0)["results"][0]
    assert entry["match_message_id"] == ids[1]


def test_store_tool_search_filters_and_pagination_without_fts(store):
    for sid, source, started in [("one", "cli", 100), ("two", "cli", 200), ("hidden-source", "subagent", 300)]:
        seed_session(store, sid, source)
        raw_holder(store)._execute_write(lambda conn: conn.execute(
            "UPDATE sessions SET started_at = ? WHERE id = ?", (started, sid)))
        seed_messages(store, sid, {"role": "assistant", "tool_calls": [call("terminal", {"command": "zellij"})], "timestamp": started})
    raw_holder(store)._fts_stale = True
    kwargs = dict(query="zellij", tool_names=["terminal"], exclude_sources=["subagent"], fields=("id", "session_id"))
    assert [h.session_id for h in store.search.search_messages(**kwargs, limit=1, offset=1)] == ["one"]
    assert [h.session_id for h in store.search.search_messages(**kwargs, sort=SearchSort.OLDEST)] == ["one", "two"]
    assert [h.session_id for h in store.search.search_messages(**kwargs, after_ts=150, before_ts=250)] == ["two"]
    assert [h.session_id for h in store.search.search_messages(**kwargs, session_ids=["one"])] == ["one"]
    assert store.search.search_messages("", tool_names=[]) == ()
    assert search(store, tool_name="terminal", exclude_session_ids=["two"])["results"][0]["session_id"] == "one"


@pytest.mark.parametrize("window", [0, 1, 2, 20])
def test_plain_search_and_scroll_honor_exact_window(store, window):
    seed_session(store, "plain", "cli")
    ids = seed_messages(store, "plain", *[
        {"role": "user", "content": "needle" if i == 4 else "padding"} for i in range(10)])
    expected = ids[max(0, 4-window):5+window]
    for kwargs in ({"query": "needle"}, {"query": "needle", "session_id": "plain"}):
        entry = search(store, window=window, **kwargs)["results"][0]
        assert [m["id"] for m in entry["messages"]] == expected
    assert [m["id"] for m in search(store, session_id="plain", around_message_id=ids[4], window=window)["messages"]] == expected


def test_schema_and_registered_handler_forward_tool_filter(store):
    from tools.registry import registry
    schema = SESSION_SEARCH_SCHEMA["parameters"]["properties"]
    assert "tool_name" in schema and schema["window"]["minimum"] == 0
    seed_session(store, "calls", "cli")
    seed_messages(store, "calls", {"role": "assistant", "tool_calls": [call("terminal", {"command": "pwd"})]})
    # The handler opens its reader from the provided legacy db path.
    result = json.loads(registry.get_entry("session_search").handler({"tool_name": "terminal", "window": 0}, db=raw_holder(store)))
    assert result["success"] and result["count"] == 1


def test_inline_executor_keeps_implicit_tool_window(store):
    from types import SimpleNamespace
    from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext
    seed_session(store, "inline", "cli")
    ids = seed_messages(store, "inline", *[
        {"role": "assistant", "content": "padding"} for _ in range(4)],
        {"role": "assistant", "tool_calls": [call("terminal", {"command": "pwd"})]})
    agent = SimpleNamespace(_get_session_db_for_recall=lambda: store, persistence=store, session_id="caller")
    ctx = InlineToolContext(effective_task_id="task", tool_call_id="call")
    result = json.loads(INLINE_TOOL_EXECUTORS["session_search"](agent, {"tool_name": "terminal"}, ctx))
    assert [m["id"] for m in result["results"][0]["messages"]] == ids[-2:]


def test_title_search_honors_zero_window(store):
    seed_session(store, "titled", "cli", title="Remembered title")
    ids = seed_messages(store, "titled", *[{"role": "user", "content": "padding"} for _ in range(10)])
    entry = search(store, query="Remembered title", window=0)["results"][0]
    assert [m["id"] for m in entry["messages"]] == ids[:1]
    assert not entry["bookend_start"] and not entry["bookend_end"]


def test_tool_filter_preserves_compacted_and_live_visibility(store):
    seed_session(store, "visibility", "cli")
    ids = seed_messages(store, "visibility", *[
        {"role": "assistant", "tool_calls": [call("terminal", {"command": "pwd"})]} for _ in range(3)])
    raw_holder(store)._execute_write(lambda conn: conn.executemany(
        "UPDATE messages SET active = 0, compacted = ? WHERE id = ?", [(1, ids[0]), (0, ids[1])]))
    hits = store.search.search_messages("", tool_names=["terminal"])
    assert {h.message_id for h in hits} == {ids[0], ids[2]}
    result = search(store, session_id="visibility", tool_name="terminal", current_session_id="visibility", window=0)
    assert [r["match_message_id"] for r in result["results"]] == ids[:1]

