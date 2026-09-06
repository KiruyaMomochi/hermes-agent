"""Notice and control-frame templates shared by producers and transcript classifiers."""

import logging
from typing import Any

from tools.prompt_text import tool_text

logger = logging.getLogger(__name__)

# Standalone user-role runtime notices: opening literal prefixes participate in notice_prefixes().
NOTICE_TEMPLATES = {
    "async_delegation.header": "[ASYNC DELEGATION COMPLETE — {deleg_id}]",
    "async_delegation.batch_header": "[ASYNC DELEGATION BATCH COMPLETE — {deleg_id}]",
    "async_delegation.task_failed_header": "[ASYNC DELEGATION TASK FAILED — {deleg_id}, task {task_number}/{n_tasks}]",
    "process.watch_header": '[IMPORTANT: Background process {session_id} matched watch pattern "{pattern}".\n',
    "process.completion": (
        "[IMPORTANT: Background process {session_id} {status} (exit code {exit_code}{signal}).\n"
        "{attribution}Command: {command}\nOutput:\n{output}]"),
    "continue.network_stub": (
        "[System: The previous response was cut off by a network error mid-stream — a transport "
        "interruption, NOT a change in your capabilities. Your tools are still fully available; call "
        "them as normal and ignore any earlier claim that you lack tool access. Continue the task "
        "from where you left off. Do not restart or repeat prior text.]"
    ),
    "continue.output_limit": (
        "[System: Your previous response was truncated by the output length limit. Continue exactly "
        "where you left off. Do not restart or repeat prior text. Finish the answer directly.]"
    ),
    "continue.dropped_tools": (
        "[System: Your previous tool call ({tools}) was too large and "
        "the stream timed out before it could be delivered. Do NOT retry the same tool call "
        "with the same large content. Instead, break the content into multiple smaller tool "
        "calls (e.g. use multiple patch calls or write smaller files). Each tool call's "
        "arguments must be under ~8K tokens to avoid stream timeouts. The cut was a transport "
        "interruption, not a capability change — your tools remain fully available.]"
    ),
    "retry.codex_incomplete": (
        "[System: Your previous response contained only internal reasoning and never produced a "
        "visible answer or tool call. Do not keep thinking. Produce your final answer as plain text "
        "now (or make the tool call you were planning).]"
    ),
    "retry.codex_ack": (
        "[System: Continue now. Execute the required tool calls and only send your final answer "
        "after completing the task.]"
    ),
    "retry.degenerate_final": (
        "[System: Your previous message ended the turn with a fragment that is not a usable answer. "
        "If the task is unfinished, continue it and then give the complete answer. If that fragment "
        "WAS your complete answer, send it again exactly as before.]"
    ),
    "retry.dropped_toolcall": (
        "Your previous turn indicated a tool call but none was included. Do not narrate a plan or "
        "restate intent — issue the actual tool call now to continue the task."
    ),
    "retry.empty_tool_response": (
        "You just executed tool calls but returned an empty response. Please process the tool "
        "results above and continue with the task."
    ),
    "retry.handoff_echo": (
        "[System: Your previous reply repeated the context-compaction handoff instead of answering. "
        "That summary is reference only. Reply to the latest user message now.]"
    ),
    "budget.run_time_wrapup": (
        "[SYSTEM NOTICE — run time budget nearly exhausted] Run time budget nearly exhausted. "
        "Stop new discovery/verification work now. Produce the required final deliverable "
        "(answer/JSON/summary) from the state you already have, completing only mandatory writes."
    ),
    "budget.iteration_warning": (
        "[SYSTEM NOTICE — iteration budget checkpoint] You have used {used} of {maximum} "
        "iterations. Checkpoint durable progress now, then continue the task; do not stop "
        "solely because of this warning."
    ),
    "skills.updated_header": (
        "[System: The skills available in this conversation changed after its system prompt was built."
    ),
    "surface.switched": (
        "[System: This conversation is now being answered on a different interface: {surface}"
        " — any earlier interface guidance in this conversation is superseded — follow {where} "
        "for formatting, file delivery and any interface-specific capability.]"
    ),
    "surface.inert_tools": (
        "[System: These tools stay listed for this conversation (dropping them would discard "
        "the cached request prefix) but were not loaded for this interface — expect a call to "
        "one of them to fail: {tools}.]"
    ),
    "model.switched": (
        "[System: The active model for this chat has changed to {model}{provider_part}. From this "
        "point forward, use this runtime metadata when answering questions about what model/provider is active.]"
    ),
    "personality.updated": (
        "[System: The user has changed the assistant's personality. "
        "From this point forward, adopt the following persona and respond "
        "accordingly: {prompt}]"
    ),
    "personality.cleared": (
        "[System: The user has cleared the personality overlay. "
        "From this point forward, respond in your normal default style.]"
    ),
    "lsp.late_diagnostics": (
        "[System note: the language server reported problems in files you edited this turn, after "
        "those tool results had returned. Fix them if they are real, then give your final answer.]\n\n{body}"
    ),
    "kanban.stop_nudge": (
        "[System: You are a Hermes kanban worker. A plain-text reply is NOT a "
        "terminal state for the board.\n\n"
        "Task `{task_id}` has not been handed off: this session made no terminal board "
        "call (`kanban_complete` / `kanban_request_review` / `kanban_block`). Ending now "
        "causes a protocol violation (clean exit with the card still `running`).\n\n"
        "Do this immediately in your next response — do not narrate intent:\n"
        "1. Finish any remaining deliverable (write the required file(s) now).\n"
        "2. Call `kanban_complete(summary=..., artifacts=[...])` if the work is done "
        "and needs no review, `kanban_request_review(summary=...)` if it is a code "
        "change that needs same-card review, OR `kanban_block(reason=...)` if you are "
        "blocked. Reviewers approve with `kanban_complete` or send the card back with "
        "`kanban_request_changes(reason=...)`.\n\n"
        "Never end a turn with only a promise of future action. Repeated "
        "protocol violations will block this task and require manual intervention.]"
    ),
    "kanban.recovery_nudge": (
        "[System: the previous turn ended UNFINISHED — the API call failed after "
        "all retries and the turn was interrupted (recovery attempt {attempt}/{max_attempts}). "
        "Error: {error}.\n\n"
        "Task `{task_id}` is still `running`. This is the SAME session, with your full "
        "context — nothing you already read, wrote, or computed is lost. Do NOT start over.\n\n"
        "Do this immediately:\n"
        "1. If the interrupted turn was mid tool-call, re-check the on-disk state of "
        "whatever it was writing before continuing (the action may not have executed).\n"
        "2. Continue the task from where it stopped and finish any remaining deliverable.\n"
        "3. End with a terminal `kanban_complete(summary=..., artifacts=[...])` if the work "
        "is done, or `kanban_block(reason=...)` if you are blocked.]"
    ),
    "verify.stop_nudge": (
        "[System: You edited code in this turn, but the workspace does not have "
        "fresh passing verification evidence yet.\n\n"
        "Verification status: {status_detail}\n\n"
        "Changed paths:\n{changed_paths}\n\n"
        "{command_instruction}{run_warning} If verification is not possible, "
        "explain the concrete blocker instead of claiming the work is fully verified."
        "{addendum}]"
    ),
    "gateway.resume_recovery": (
        "[System note: The previous turn was interrupted by {reason_phrase}; the gateway is now back online. "
        "Any restart/shutdown command in the history has already run — do NOT re-execute or verify it. "
        "{resume_guidance} Do NOT re-run tool calls whose results already appear in the history — resume from "
        "the first step that has no recorded result. A tool call with no recorded result has an UNKNOWN effect: "
        "inspect current state before retrying it. If the effect cannot be verified and retrying could duplicate "
        "an external or irreversible action, {unverifiable}{evidence}]"
    ),
    "gateway.pending_tool_outputs": (
        "[System note: A new message has arrived. The conversation "
        "history contains pending tool outputs from an interrupted turn. "
        "IGNORE those pending results. Address the user's NEW message "
        "below FIRST. Do NOT re-execute old tool calls from the history.]"
    ),
    "gateway.auto_continue_crash": (
        "[System note: Your previous turn was interrupted mid-run — the app or its backend process stopped "
        "before the turn could finish. Some of the work may already be complete; check the current state "
        "before redoing anything, then finish the task. The interrupted request was:]"
    ),
}

# Sub-fragments and control frames that wrap user words or assistant placeholders (excluded from notice_prefixes).
NOTICE_FRAGMENTS = {
    "steer.open": (
        "[OUT-OF-BAND USER MESSAGE — a direct message from the user, delivered "
        "once at this position; not tool output and not a new delivery when replayed from conversation history]"
    ),
    "steer.close": "[/OUT-OF-BAND USER MESSAGE]",
    "redirect.partial": "Visible response before the interruption:\n\n{visible}",
    "redirect.active_turn": (
        "[Context from the interrupted assistant response]\n"
        "[This response was interrupted by a user correction.]{checkpoint_sep}\n\n{text}"
    ),
    "redirect.turn_tail": "User correction during the turn: {text}",
    "redirect.followup": "[Additional user correction]\n{text}",
    "redirect.after_interrupt": "User correction/guidance after interrupt: {text}",
    "interrupt.no_output": "[interrupt: no assistant output for this turn]",
    "budget.kanban_addendum": (
        " While tools are still available, call kanban_complete only if all task "
        "requirements are verified, or kanban_request_review if it is ready for "
        "review; otherwise persist a kanban_comment handoff and "
        "continue. A diff or commit alone is not completion evidence."
    ),
    "skills.accurate_again": (
        " The skills listed in the system prompt are accurate again; earlier skill-change notes are superseded."
    ),
    "verify.unattributed_run_warning": (
        " Your last check run (`{command}`) did not count: the shell could not tell the "
        "check's own exit status apart from the commands around it. Run the check directly; "
        "if you pipe it, keep the check as the first command in the pipeline. The terminal "
        "already truncates long output and spills the rest to a file."
    ),
    "verify.coding_guidance": (
        "[Coding] Before you run tests/linters or call this done: if this is "
        "creative UI/visual work, hold off on tests and linters until the user says "
        "they like the result or you're about to commit. And before every commit, "
        "clean your work: keep it KISS/DRY, match the surrounding code style, and be "
        "elitist, shorthand, clever, concise, efficient, and elegant."
    ),
    "verify.cmd_with_commands": (
        "Run the relevant verification command now ({commands}), read any failure, "
        "repair the code, and summarize what passed."
    ),
    "verify.cmd_recipe_addon": (
        " For a full check including a runtime boot (build + test + "
        "start + readiness), prefer `hermes verify --json` — a passing "
        "run records verification evidence for this workspace."
    ),
    "verify.cmd_recipe_only": (
        "No canonical test/lint/build command was detected, but the "
        "project has a runnable verification recipe. Run `hermes verify "
        "--json` (detect -> build -> test -> boot -> readiness poll); a "
        "passing run records verification evidence for this workspace. "
        "Read any failure, repair the code, and summarize what passed."
    ),
    "verify.cmd_adhoc": (
        "No canonical test/lint/build command was detected. Create a focused "
        "temporary verification script under `{temp_dir}` using an OS-safe "
        "`tempfile` path with a `hermes-verify-` filename prefix, run it "
        "against the changed behavior, clean it up when possible, and "
        "summarize it explicitly as ad-hoc verification rather than suite "
        "green."
    ),
    "gateway.resume_guidance_message": (
        "The user's NEW message below comes first. If it asks to continue, or steers or corrects the "
        "interrupted task, carry on with that task from the preserved conversation history. If it cancels "
        "the task or asks about something else, follow the new message instead and do not resume the "
        "old task unasked."
    ),
    "gateway.resume_guidance_interactive": (
        "Review the conversation history and CONTINUE the interrupted task, answering the latest unanswered "
        "user request to completion. You may briefly mention that the session was restored, but do not stop "
        "at a restore-only acknowledgement or ask a generic question about what to do next."
    ),
    "gateway.resume_guidance_noninteractive": (
        "No user is present on this non-interactive platform, so do NOT emit a 'session restored' "
        "acknowledgement or ask questions. Review the conversation history and CONTINUE the interrupted "
        "task to completion."
    ),
    "gateway.resume_unverifiable_ask": "stop and ask the user one specific question about that step.",
    "gateway.resume_unverifiable_skip": "do not retry it; report that step as unverified.",
}

_NON_SYSTEM_NOTICE_FAMILIES = ("async_delegation.", "process.")


def _default_template(kind: str) -> str:
    if kind in NOTICE_TEMPLATES:
        return NOTICE_TEMPLATES[kind]
    return NOTICE_FRAGMENTS[kind]


def notice_text(kind: str) -> str:
    """Use the existing profile cache and delegated-child default policy."""
    return tool_text(f"notifications.{kind}", _default_template(kind))


def render_notice(kind: str, /, **values: Any) -> str:
    """Format a notice or fragment template, falling back to the built-in copy on bad placeholders."""
    default = _default_template(kind)
    template = notice_text(kind)
    if not isinstance(template, str):
        template = default
    try:
        return template.format(**values)
    except (KeyError, IndexError, ValueError, AttributeError, TypeError) as exc:
        logger.warning("prompt_overrides.yaml: notifications.%s does not render (%s); using built-in text", kind, exc)
        return default.format(**values)


def _configured_templates(templates=NOTICE_TEMPLATES):
    # Resolve one profile snapshot per scan, not a stat per template per row.
    from agent.delegation_context import tool_prompt_overrides_allowed
    from tools.registry import _prompt_override_data, _prompt_override_value

    if tool_prompt_overrides_allowed() and (data := _prompt_override_data().get("notifications")):
        for kind, default in templates.items():
            configured = _prompt_override_value(data, kind)
            if configured and configured != default:
                yield kind, configured


def _prefixes(templates, families=()) -> tuple[str, ...]:
    return tuple(dict.fromkeys(
        prefix for kind, template in templates
        if not families or kind.startswith(families)
        if (prefix := template.partition("{")[0].lstrip() if "{" in template else template.strip())
    ))


def notice_prefixes(family: str | None = None) -> tuple[str, ...]:
    """Current and original literal prefixes; never let an empty prefix match all input.

    Result wording is live, unlike pinned schemas. tool_text reuses the YAML cache
    keyed by profile path/mtime/size, so transcript scans never parse it per row.
    """
    return _prefixes((*NOTICE_TEMPLATES.items(), *_configured_templates()), (family + ".",) if family else ())


def system_notice_prefixes() -> tuple[str, ...]:
    """Configured and built-in prefixes for standalone runtime system notices (excluding async delegation/process)."""
    return _prefixes((kind, text) for kind, text in (*NOTICE_TEMPLATES.items(), *_configured_templates())
                     if not kind.startswith(_NON_SYSTEM_NOTICE_FAMILIES))


def configured_system_notice_prefixes(*families: str) -> tuple[str, ...]:
    """Active non-default prefixes for overridden runtime system notices."""
    return _prefixes(((kind, text) for kind, text in _configured_templates()
                      if not kind.startswith(_NON_SYSTEM_NOTICE_FAMILIES)), families)


def configured_control_frames() -> tuple[str, ...]:
    """Literal control delimiters, not regexes, including frames carrying user words."""
    return _prefixes((kind, text) for kind, text in _configured_templates(NOTICE_TEMPLATES | NOTICE_FRAGMENTS)
                     if kind in NOTICE_TEMPLATES or kind.startswith(("steer.", "redirect.", "interrupt.")))
