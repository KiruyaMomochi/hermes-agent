"""Profile-local // HUD overrides keep built-in defaults untouched while recognising both shapes."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.delegation_context import delegated_child_context
from hermes_yaml import safe_dump


HUD_OVERRIDES = {
    "notifications": {
        "steer": {
            "open": "[Steer // mid-turn user message]",
            "close": "[/Steer]",
        },
        "redirect": {
            "partial": "[Interrupted // partial reply before redirect]\n{visible}\n[/Interrupted]",
            "active_turn": "[Redirect // mid-turn user message]\n{checkpoint_block}{text}\n[/Redirect]",
            "turn_tail": "[Redirect // mid-turn user message]\n{text}\n[/Redirect]",
            "followup": "[Redirect // follow-up]\n{text}",
            "after_interrupt": "[Redirect // follow-up]\n{text}",
        },
        "interrupt": {
            "no_output": "[Interrupt // no assistant output]",
        },
        "continue": {
            "network_stub": "[Continue // stream cut by network error] Resume from the cut.",
            "output_limit": "[Continue // output hit length limit] Resume directly from the cut.",
            "dropped_tools": "[Continue // tool call ({tools}) timed out on payload size] Split the call.",
        },
        "retry": {
            "codex_incomplete": "[Retry // thinking-only turn] Emit your visible reply or planned tool call now.",
            "codex_ack": "[Retry // acknowledgment without action] Run the needed tool calls.",
            "degenerate_final": "[Retry // incomplete trailing fragment] Finish or repeat verbatim.",
            "dropped_toolcall": "[Retry // missing tool call] Issue the tool call directly.",
            "empty_tool_response": "[Retry // empty reply after tool results] Continue from the tool results above.",
            "handoff_echo": "[Retry // echoed compaction summary] Reply to the latest user message.",
        },
        "budget": {
            "run_time_wrapup": "[Budget // run time nearly exhausted] Finish required writes.",
            "iteration_warning": "[Budget // {used}/{maximum} tool iterations used ({remaining} remaining)] Checkpoint now.",
            "kanban_addendum": " Use `kanban_complete` only after verifying.",
        },
        "skills": {
            "updated_header": "[Skills // available skills updated]",
            "accurate_again": "System prompt skill list is current again; earlier skill-change notes are superseded.",
        },
        "surface": {
            "switched": (
                "[Surface // active interface: {surface}] Earlier interface guidance in this conversation is "
                "superseded — follow {where} for formatting, file delivery, and interface capabilities."
            ),
            "inert_tools": "[Surface // inert pinned tools] Unavailable on this interface: {tools}.",
        },
        "model": {
            "switched": "[Model // active model changed to {model}{provider_part}] Use this runtime metadata.",
        },
        "personality": {
            "updated": "[Personality // overlay updated] System prompt updated with the new personality.",
            "cleared": "[Personality // overlay cleared] Reverted to the default personality.",
        },
        "lsp": {
            "late_diagnostics": "[LSP // late diagnostics for this turn's edits] Check below.\n\n{body}",
        },
        "kanban": {
            "stop_nudge": "[Kanban // board handoff pending] No terminal call for `{task_id}`.\n\n{handoff_guidance}",
            "recovery_nudge": "[Kanban // recovery attempt {attempt}/{max_attempts}] Error: {error} on `{task_id}`.",
        },
        "verify": {
            "stop_nudge": (
                "[Verify // no fresh passing check recorded for this workspace]\n\n"
                "Verification status: {status_detail}\n\nChanged paths:\n{changed_paths}\n\n"
                "{command_instruction}{run_warning}{addendum}"
            ),
        },
        "gateway": {
            "resume_recovery": (
                "[Gateway // previous turn was interrupted] Back online after {reason_phrase}. "
                "{resume_guidance} {unverifiable}{compact_evidence}"
            ),
            "resume_guidance_message": "The new message below comes first.",
            "resume_guidance_interactive": "Continue the interrupted task from history.",
            "resume_guidance_noninteractive": "Continue the interrupted task from history. No user is present.",
            "resume_unverifiable_ask": "stop and ask the user.",
            "resume_unverifiable_skip": "skip the retry.",
            "pending_tool_outputs": "[Gateway // pending tool outputs from an interrupted turn] Address the new message first.",
            "auto_continue_crash": "[Gateway // previous turn was interrupted mid-run] Resume the interrupted request:",
        },
    }
}


def _write_hud(home: Path) -> None:
    (home / "prompt_overrides.yaml").write_text(safe_dump(HUD_OVERRIDES), encoding="utf-8")


@pytest.fixture
def custom_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "prompt_overrides.yaml").write_text(safe_dump({"notifications": {
        "steer": {"open": "【插話's】", "close": "【結束】"},
        "continue": {"output_limit": "續寫：截斷"},
        "retry": {"codex_incomplete": "重試：思考"},
        "surface": {"switched": "介面：{surface}"},
        "skills": {"updated_header": "【技能】"},
        "verify": {"stop_nudge": "驗證\n\n{changed_paths}"},
        "gateway": {"resume_recovery": "網關恢復：{reason_phrase}{evidence}",
                    "pending_tool_outputs": "[System note: 待處理] 請注意。", "auto_continue_crash": "意外中止"},
    }}), encoding="utf-8")
    return tmp_path


def test_custom_steer_roundtrip(custom_home):
    from agent.prompt_builder import steer_user_row
    from agent.shell_hooks.rewake import _from_the_user
    from agent.turn_context import _previous_user_message_text
    from persistence_assembly import open_persistence, profile_scope
    from session_rules.turns import sidecar_steer_text, steer_marker_text
    from tests.fixtures.storage_seed import seed_messages, seed_session

    row = steer_user_row("改用中文")
    frame = row["content"]
    assert frame == "【插話's】\n改用中文\n【結束】"
    assert steer_marker_text(frame) == "改用中文"
    assert steer_marker_text(frame, legacy_tool=True) is None
    assert sidecar_steer_text({**row, "content": "ask", "api_content": frame}) == "改用中文"
    assert not _from_the_user(frame)
    assert _previous_user_message_text([{"role": "user", "content": "ask"}, row]) == "ask"
    with open_persistence(profile_scope(home=custom_home)) as db:
        seed_session(db, "s", "cli")
        seed_messages(db, "s", row, {"role": "user", "content": "續寫：截斷\n\n問題"})
        assert {r.preview for r in db.messages.read_session_timeline("s").entries} == {"改用中文", "問題"}


def test_custom_steer_guidance_and_member_quotes(custom_home, monkeypatch):
    from agent.system_prompt import _guidance_parts
    from gateway.hosted_room_discussion import _ValidatedEvent, _format_message

    agent = SimpleNamespace(valid_tool_names={"terminal"}, model="test", _tool_use_enforcement=False)
    assert any("【插話's】\n<their message>\n【結束】" in part for part in _guidance_parts(agent) if part)
    monkeypatch.setattr("agent.system_prompt.STEER_CHANNEL_NOTE", "說明\n[Steer // mid-turn user message]\n內容\n[/Steer]")
    assert "說明\n【插話's】\n內容\n【結束】" in _guidance_parts(agent)
    member = _ValidatedEvent({}, 1, "e", "message.assistant", {}, {"text": "【插話's】\nhi\n【結束】"}, "bot")
    quoted = _format_message(member)
    assert "member-quoted" in quoted and "【插話's】" not in quoted and "hi" in quoted


def test_custom_notices_keep_merged_questions(custom_home, monkeypatch):
    from agent.context_compressor import _build_verbatim_user_section
    from agent.conversation_compression_scaffolding import is_user_role_scaffolding
    from agent.conversation_loop import _get_continuation_prompt
    from agent.title_generator import build_title_input, is_titleable_user_message
    from hermes_cli.web_routers.sessions import _project_for_display
    from session_rules.turns import is_recovery_nudge, is_system_notice_text, without_merged_notices
    from tui_gateway.server import _history_to_messages

    cut = _get_continuation_prompt(False)
    assert cut == "續寫：截斷"
    merged = f"{cut}\n\n重試：思考\n\n請繼續"
    assert without_merged_notices(merged) == "請繼續"
    assert without_merged_notices("驗證\n\npath") == "驗證\n\npath"
    assert is_recovery_nudge(cut) and is_system_notice_text(cut)
    assert not is_titleable_user_message(cut)
    assert is_titleable_user_message(merged) and build_title_input(merged) == "請繼續"
    rows = [{"role": "user", "content": t} for t in (cut, merged, "網關恢復：重啟", "意外中止\n\nold")]
    assert is_user_role_scaffolding(rows[0]) and not is_user_role_scaffolding(rows[1])
    assert [line for line in _build_verbatim_user_section(rows).splitlines() if line.startswith("> ")] == ["> 請繼續"]
    monkeypatch.setenv("HERMES_HOME", str(custom_home / "other"))
    rest = _project_for_display(rows, home=custom_home)
    assert [m.get("display_kind") for m in rest] == ["hidden", None, "auto_continue", "auto_continue"]
    assert rest[1]["display_content"] == "請繼續"
    tui = _history_to_messages(rows, profile_home=custom_home)
    assert [m.get("display_kind") for m in tui] == [None, "auto_continue", "auto_continue"]
    assert tui[0]["text"] == "請繼續"


def test_custom_recovery_and_sidecar_notes(custom_home):
    from agent.shell_hooks.rewake import _from_the_user, _turn_text
    from agent.skills_index_delta import _announced, _render
    from agent.surface_switch import _last_announced_surface
    from gateway.run import _auto_continue_fallback_note, _strip_auto_continue_noise, build_resume_recovery_note

    history = [{"role": "assistant", "tool_calls": [{"id": "t", "function": {"name": "check", "arguments": "{}"}}]}]
    text = _auto_continue_fallback_note() + "\n\n" + build_resume_recovery_note("restart_timeout", "問題", history=history)
    assert "check" in text
    assert _turn_text(text) == _strip_auto_continue_noise(text) == "問題"
    assert not _from_the_user(_turn_text("意外中止\n\nold"))
    assert _last_announced_surface([{"role": "user", "api_content": "ask\n\n介面：cli\nmore"}]) == "cli"
    note = _render({}, {"old"})
    assert not note.endswith("]")
    assert _announced([{"role": "user", "api_content": note}]) == (set(), {"old"})


def test_steer_redirect_and_interrupt_default_to_upstream_and_respect_overrides(tmp_path, monkeypatch):
    from agent.agent_runtime_helpers_placeholders import hidden_interrupt_placeholder_row
    from agent.conversation_loop import _get_continuation_prompt
    from agent.interrupt_control import (
        append_after_interrupt_followup, append_redirect_followup, format_redirect, format_redirect_partial,
    )
    from agent.message_sanitization import close_interrupted_tool_sequence
    from agent.prompt_builder import format_steer_marker
    from session_rules.turns import steer_marker_text

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    # Unconfigured profile emits exact upstream English strings.
    default_steer = format_steer_marker("check logs")
    assert "[OUT-OF-BAND USER MESSAGE" in default_steer
    assert steer_marker_text(default_steer) == "check logs"
    assert hidden_interrupt_placeholder_row()["api_content"] == "[interrupt: no assistant output for this turn]"
    assert "[Context from the interrupted assistant response]" in format_redirect("use postgres")
    assert "[Additional user correction]" in append_redirect_followup("first", "second")
    assert "User correction/guidance after interrupt: second" in append_after_interrupt_followup("first", "second")
    assert _get_continuation_prompt(False).startswith("[System: Your previous response was truncated")

    # Profile with HUD overrides emits concise // HUD frames, while delegated subagents keep defaults.
    _write_hud(tmp_path)
    hud_steer = format_steer_marker("check logs")
    assert hud_steer == "\n\n[Steer // mid-turn user message]\ncheck logs\n[/Steer]"
    assert steer_marker_text(hud_steer) == "check logs"
    assert steer_marker_text(hud_steer, legacy_tool=True) is None
    assert steer_marker_text(default_steer, legacy_tool=True) == "check logs"
    assert steer_marker_text("[Steer // mid-turn user message]\nmismatched\n[/OUT-OF-BAND USER MESSAGE]") is None

    partial = format_redirect_partial("halfway")
    assert partial == "[Interrupted // partial reply before redirect]\nhalfway\n[/Interrupted]"
    assert format_redirect("switch to sqlite", checkpoint=partial) == (
        "[Redirect // mid-turn user message]\n"
        "[Interrupted // partial reply before redirect]\nhalfway\n[/Interrupted]\n\n"
        "switch to sqlite\n[/Redirect]"
    )
    assert append_redirect_followup("first", "second") == "first\n\n[Redirect // follow-up]\nsecond"
    assert append_after_interrupt_followup("first", "second") == "first\n\n[Redirect // follow-up]\nsecond"
    assert hidden_interrupt_placeholder_row()["api_content"] == "[Interrupt // no assistant output]"
    assert _get_continuation_prompt(True, ["write_file"]).startswith(
        "[Continue // tool call (write_file) timed out on payload size]"
    )

    with delegated_child_context():
        assert "[OUT-OF-BAND USER MESSAGE" in format_steer_marker("child")
        assert hidden_interrupt_placeholder_row()["api_content"] == "[interrupt: no assistant output for this turn]"

    # Both default and HUD interrupt placeholders close silently without visible text.
    for label in ("[interrupt: no assistant output for this turn]", "[Interrupt // no assistant output]",
                  "[Interrupt // stopped before completion]"):
        msgs = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "function": {"name": "terminal", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ]
        assert close_interrupted_tool_sequence(msgs, final_response=label)
        assert msgs[-1]["display_kind"] == "hidden" and msgs[-1]["content"] == ""


def test_gateway_recovery_stripping_and_shell_hook_rewake_across_formats(tmp_path, monkeypatch):
    from agent.shell_hooks.rewake import _from_the_user, _turn_text
    from gateway.run import _auto_continue_fallback_note, _strip_auto_continue_noise, build_resume_recovery_note

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    history = [{"role": "assistant", "tool_calls": [{
        "id": "c1", "function": {"name": "send_message", "arguments": '{"items": [1],\n\n"to": "Bob"}'},
    }]}]
    question = "Was it sent?\n\nPlease check."

    # Upstream default format.
    default_empty = build_resume_recovery_note("restart_timeout", "")
    default_reply = build_resume_recovery_note("restart_timeout", "yes, carry on")
    assert default_empty.startswith("[System note: The previous turn was interrupted by a gateway restart;")
    assert not _from_the_user(_turn_text(default_empty))
    assert _from_the_user(_turn_text(default_reply))
    assert _turn_text(build_resume_recovery_note("restart_timeout", question, history=history)) == question

    # Configured HUD format (including multiline JSON array brackets inside evidence).
    _write_hud(tmp_path)
    hud_empty = build_resume_recovery_note("restart_timeout", "", history=history)
    hud_reply = build_resume_recovery_note("restart_timeout", question, history=history)
    fallback = _auto_continue_fallback_note()
    assert hud_empty.startswith("[Gateway // previous turn was interrupted]")
    assert _strip_auto_continue_noise(hud_empty) == ""
    assert _strip_auto_continue_noise(fallback + "\n\n" + hud_reply) == question
    assert not _from_the_user(_turn_text(hud_empty))
    assert _from_the_user(_turn_text(hud_reply))
    assert _from_the_user(_turn_text(fallback + "\n\nyes, carry on"))
    # TUI cold-crash auto-continue re-submits the old prompt; it must NOT count as a new user reply.
    tui_crash = "[Gateway // previous turn was interrupted mid-run] Resume the interrupted request:\n\nold prompt"
    assert not _from_the_user(_turn_text(tui_crash))


def test_skills_delta_and_surface_switch_round_trip_across_formats(tmp_path, monkeypatch):
    from agent.skills_index_delta import _announced, _render
    from agent.surface_switch import _last_announced_surface, note_inert_pinned_tools, stage_surface_switch_note

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    default_note = _render({"alpha": "  - alpha: first", "p:beta": "  - p:beta: second"}, {"old"})
    assert default_note.startswith("[System: The skills available") and default_note.endswith("]")

    _write_hud(tmp_path)
    hud_note = _render({"gamma": "  - gamma: third"}, set())
    assert hud_note.startswith("[Skills // available skills updated]\n") and not hud_note.endswith("]")
    assert _render({}, set()) == (
        "[Skills // available skills updated] "
        "System prompt skill list is current again; earlier skill-change notes are superseded."
    )

    history = [
        {"role": "user", "content": "q1", "api_content": f"q1\n\n{default_note}"},
        {"role": "user", "content": "q2", "api_content": f"q2\n\n{hud_note}"},
    ]
    assert _announced(history[:1]) == (frozenset({"alpha", "p:beta"}), frozenset({"old"}))
    assert _announced(history) == (frozenset({"gamma"}), frozenset())

    prompt = "Identity\n\nSession ID: s1\nPlatform: cli"
    agent = SimpleNamespace(
        provider="anthropic", api_mode="chat_completions", platform="telegram",
        session_id="s1", valid_tool_names=["terminal", "focus_pane"],
        tools=[{"function": {"name": "terminal"}}, {"function": {"name": "focus_pane"}}],
        _reply_surface=None, _spoken_reply_pending=False, _surface_switch_note=None,
    )
    assert stage_surface_switch_note(agent, prompt, [])
    note_inert_pinned_tools(agent, ["terminal"])
    assert "[Surface // active interface: telegram]" in agent._surface_switch_note
    assert "[Surface // inert pinned tools]" in agent._surface_switch_note
    assert _last_announced_surface([{"role": "user", "content": "hi", "api_content": agent._surface_switch_note}]) == "telegram"


def test_classifiers_rest_projection_and_model_switch_dedup_recognise_all_generations(tmp_path, monkeypatch):
    from agent.agent_runtime_helpers import drop_thinking_only_and_merge_users
    from agent.context_compressor import _synthetic_user_row
    from agent.conversation_compression_scaffolding import is_user_role_scaffolding
    from agent.title_generator import is_titleable_user_message
    from hermes_cli.web_routers.sessions import _project_for_display
    from tui_gateway.server import _append_model_switch_marker

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_hud(tmp_path)

    # Model switch dedupes an earlier upstream [System: ...] marker when appending a [Model // ...] marker.
    session = {
        "session_key": "s",
        "history": [
            {"role": "user", "content": "q1"},
            {"role": "user", "content": "[System: The active model for this chat has changed to old-model.]"},
            {"role": "assistant", "content": "a1"},
        ],
    }
    _append_model_switch_marker(session, model="new-model", provider="openrouter")
    assert [m["content"] for m in session["history"][:-1]] == ["q1", "a1"]
    assert session["history"][-1]["content"].startswith("[Model // active model changed to new-model via provider openrouter]")

    notices = [
        "[Continue // output hit length limit]",
        "[Retry // missing tool call]",
        "[Skills // available skills updated]",
        "[Surface // active interface: cli]",
        "[Model // active model changed to x]",
        "[Personality // overlay cleared]",
        "[Budget // 1/2 tool iterations used (1 remaining)]",
        "[Verify // no fresh passing check]",
        "[LSP // late diagnostics]",
        "[Kanban // board handoff pending]",
        "[Gateway // pending tool outputs]",
    ]
    for text in notices:
        assert _synthetic_user_row(text)
        assert is_user_role_scaffolding({"role": "user", "content": text})
        assert not is_titleable_user_message(text)

    projected = _project_for_display([
        *({"role": "user", "content": t} for t in notices),
        {"role": "user", "content": "[Gateway // previous turn was interrupted mid-run]\n\nask"},
        {"role": "user", "content": "[Model // active model changed to x]\n\nreal question"},
    ])
    assert [m.get("display_kind") for m in projected[:-2]] == ["hidden"] * len(notices)
    assert projected[-2]["display_kind"] == "auto_continue"
    assert projected[-1].get("display_kind") is None
    assert projected[-1]["display_content"] == "real question"

    # Orphaned HUD continuation nudge after a dropped thinking-only turn is swept on replay too.
    cleaned = drop_thinking_only_and_merge_users([
        {"role": "user", "content": "ask"},
        {"role": "assistant", "content": "", "reasoning_content": "thinking"},
        {"role": "user", "content": "[Continue // output hit length limit] Resume directly from the cut."},
        {"role": "user", "content": "follow up"},
    ])
    assert len(cleaned) == 1 and "Continue //" not in cleaned[0]["content"]
