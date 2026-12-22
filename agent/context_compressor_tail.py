"""Lean-mode stale-tail demotion for ContextCompressor (old tail tool results become one-line recovery stubs), and
the Skill Safety Rule the compaction handoff carries whenever its transcript holds a skill prune marker."""

from __future__ import annotations

import re
from typing import Any

# Demote tool results older than the newest N rounds so the tail budget binds
# (the tool-group alignment floor otherwise keeps ~32K of tool output alive).
_LEAN_TAIL_KEEP_TOOL_ROUNDS = 6
_LEAN_TAIL_DEMOTE_MIN_CHARS = 1_500


# Matches what ``_lean_recovery_stub`` emits, so later passes treat a demoted row as already summarised: with a session
# id and a reload marker the stub can pass the Phase-1 prune floor, and re-summarising it would drop both pointers.
_DEMOTED_STUB_RE = re.compile(r"\[[^\s\]]* output demoted at compaction — [\d,]+ chars preserved in session history\.")

# :func:`lean_tail_budget`: the lean tail never claims more than this share of the trigger. A configured
# ``threshold_tokens`` (or aux summariser ceiling) far below the window left the 10K floor at 83% of a 12K trigger, and
# the 2.5%-of-window term at 216% of it on a 1M window, so head + summary + tail stayed over threshold and every pre-API
# pass refused as "would grow" (the window-side twin is ``TAIL_MAX_CONTEXT_FRACTION``).
TAIL_MAX_THRESHOLD_FRACTION = 0.50


def lean_tail_budget(context_length: int, threshold_tokens: int) -> int:
    """Lean-mode tail selection budget: 2.5% of the window clamped to the 10K floor / 25K cap, then held to
    :data:`TAIL_MAX_THRESHOLD_FRACTION` of the trigger. At or below ``_MIN_SUMMARY_TOKENS`` the summary alone fills
    the trigger, so no tail leaves room under it and only the floor is held: trimming the recency window there
    would lose context without ending the loop."""
    from agent.context_compressor import LEAN_TAIL_CAP_TOKENS, LEAN_TAIL_FLOOR_TOKENS
    floor, window_term = LEAN_TAIL_FLOOR_TOKENS, min(LEAN_TAIL_CAP_TOKENS, int(context_length * 0.025))
    return max(lean_trigger_limit(floor, threshold_tokens, floor=True), lean_trigger_limit(window_term, threshold_tokens))


def lean_trigger_limit(tokens: int, threshold_tokens: int, *, floor: bool = False) -> int:
    """Apply the same trigger share to the nominal budget and the optional whole-row allowance."""
    from agent.context_compressor import _MIN_SUMMARY_TOKENS
    if threshold_tokens <= 0 or (not floor and threshold_tokens <= _MIN_SUMMARY_TOKENS):
        return tokens
    return min(tokens, int(threshold_tokens * TAIL_MAX_THRESHOLD_FRACTION))


def is_demoted_stub(content: str) -> bool:
    """True for a tail tool result already replaced by ``_lean_recovery_stub`` (plus an optional reload marker),
    or for a prune stub naming its archived original (re-summarizing it would drop the only pointer back)."""
    from tools.results import has_archive_pointer
    return len(content) < 1_000 and _DEMOTED_STUB_RE.match(content) is not None or has_archive_pointer(content)


def _lean_recovery_stub(tool_name: str, content_len: int, session_id: str) -> str:
    """One-line replacement for a demoted tail tool result."""
    # Search defaults to user/assistant rows, so demoted tool output needs an explicit tool filter.
    hint = (f" Recover with session_search(query=..., session_id='{session_id}', role_filter='tool', detail='full')"
            if session_id else "")
    return (
        f"[{tool_name or 'tool'} output demoted at compaction — {content_len:,} "
        f"chars preserved in session history.{hint}]"
    )


def skill_view_names_by_call_id(messages: list[dict[str, Any]]) -> dict[str, str]:
    """Map each ``skill_view`` tool-call id to the skill name it loaded."""
    from agent.context_compressor import _json_dict, _tc_get

    names: dict[str, str] = {}
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            fn = _tc_get(tc, "function", {})
            skill = _json_dict(_tc_get(fn, "arguments")).get("name") if _tc_get(fn, "name") == "skill_view" else None
            if isinstance(skill, str) and skill:
                names[str(_tc_get(tc, "id") or "")] = skill
    return names


def demote_stale_tail_tools(
    messages: list[dict[str, Any]], tail_start: int, session_id: str, marker_template: str | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Demote tail tool results older than the newest ``_LEAN_TAIL_KEEP_TOOL_ROUNDS`` rounds to recovery stubs;
    skill-marker rows untouched. A demoted ``skill_view`` body carries the canonical reload marker, as its
    Phase-1 stub does, so the model does not act on instructions it no longer has (#32106). On the local backend
    each demoted original is archived and its stub names the file (a failed write keeps that row whole). Returns
    a new list (untouched rows shared, demoted copied) and the number of rows demoted."""
    from agent.context_compressor import (
        _has_skill_pruned_marker, _is_summary_stub, _result_failure_suffix, _rewritten, _skill_pruned_marker,
    )

    rounds_seen = 0
    protected: set[int] = set()
    prev_idx = None
    for i in (i for i in range(len(messages) - 1, tail_start - 1, -1) if messages[i].get("role") == "tool"):
        rounds_seen += prev_idx is None or prev_idx - i > 1
        prev_idx = i
        if rounds_seen > _LEAN_TAIL_KEEP_TOOL_ROUNDS:
            break
        protected.add(i)
    result = list(messages)
    demoted = 0
    skills: dict[str, str] | None = None
    for i in range(tail_start, len(messages)):
        msg = messages[i]
        content = msg.get("content")
        if msg.get("role") != "tool" or i in protected or not isinstance(content, str):
            continue
        if (len(content) < _LEAN_TAIL_DEMOTE_MIN_CHARS or _has_skill_pruned_marker(content, marker_template)
                or _is_summary_stub(content)):
            continue
        stub = _lean_recovery_stub(msg.get("tool_name") or "", len(content), session_id)
        skills = skill_view_names_by_call_id(messages) if skills is None else skills
        if (skill := skills.get(str(msg.get("tool_call_id") or ""))) and not _result_failure_suffix(content):
            stub += " " + _skill_pruned_marker(skill, marker_template)
        result[i] = _rewritten(msg, stub)
        demoted += 1
    if demoted:  # the demoted originals are saved and named like the window's prune stubs
        from tools.results import archive_compaction_drops

        result, _, kept = archive_compaction_drops(messages, result, session_id)
        demoted -= kept
    return result, demoted


# Sent only where skill prune markers exist — after a compaction, riding its handoff — rather than in every
# fresh session's system prompt; adding it to a compacted transcript is the one sanctioned cache break.
SKILL_SAFETY_HEADING = "## Skill Safety Rule"
SKILL_SAFETY_RULE = (
    f"{SKILL_SAFETY_HEADING}\n"
    "A skill placeholder containing `[SKILL_PRUNED]` lost its content in context compression and is inaccessible — "
    "reload it with skill_view(name='...') before acting on anything that depends on it. After reloading, ignore any "
    "remaining `[SKILL_PRUNED]` markers for that same skill; they are historical artifacts of earlier compactions."
)


def native_anthropic_tail_prices(compressor: Any):
    """Tail prices ``messages -> [tokens per row]`` on a preserved-thinking native Anthropic route, else
    None. That route replays exactly the projected carriers minus this session's rejected signatures —
    what the preflight estimate prices — never the canonical ``reasoning`` keys. Priced over the whole
    list: whether a row's signed thinking survives conversion depends on its neighbours."""
    from agent.anthropic_thinking_policy import native_anthropic_preserves_prior_thinking

    if (getattr(compressor, "api_mode", "") or "") != "anthropic_messages" or not native_anthropic_preserves_prior_thinking(
        getattr(compressor, "base_url", ""), getattr(compressor, "model", "")
    ):
        return None
    from agent.anthropic_thinking_replay import session_rejected_thinking, strip_rejected_thinking
    from agent.context_compressor import _estimate_msg_budget_tokens
    from agent.message_sanitization import native_anthropic_row_costs

    rejected = session_rejected_thinking(
        compressor, getattr(compressor, "_session_db", None), getattr(compressor, "_session_id", ""),
        persistence=getattr(compressor, "_persistence", None),
    )

    def prices(messages: list[dict[str, Any]]) -> list[int]:
        request_copies = [dict(m) if isinstance(m, dict) else m for m in messages]
        if rejected:
            for copy in request_copies:
                strip_rejected_thinking(copy, rejected)
        return [
            _estimate_msg_budget_tokens(shadow) + thinking if isinstance(shadow, dict) else 0
            for shadow, thinking in native_anthropic_row_costs(request_copies)
        ]

    return prices


def tail_cut_pricer(compressor: Any, messages: list[dict[str, Any]], head_end: int):
    """Tail-cut walk price ``index -> tokens`` in which rows at or before the newest handoff cost nothing.

    The handoff scan folds every row up to the newest in-transcript handoff into the summary window (the tail starts
    past it), so none of them can stay in the protected tail. Charging them let the handoff row alone break the soft
    ceiling: the walk stopped on it, the window held only that handoff, and compress() returned the
    ``empty_post_handoff_window`` no-op at every trigger while the session grew past its window."""
    price = compressor._tail_row_pricer(messages)
    newest = next(
        (i for i in range(len(messages) - 1, head_end - 1, -1) if compressor._is_context_summary_message(messages[i])), -1,
    )
    return price if newest < 0 else (lambda i: 0 if i <= newest else price(i))


def tail_cut_progress_floor(compressor: Any, messages: list[dict[str, Any]], head_end: int, cut_idx: int) -> int:
    """Lowest tail cut that leaves the summary window a row the handoff scan keeps.

    The scan drops standalone handoff rows from the window, so when every row before the cut (and up to the newest
    handoff) is a handoff, the planned window is empty and compress() no-ops with ``empty_post_handoff_window``. That
    happens when the cut lands inside the tool group right after the handoff and is aligned back onto the group's
    assistant. The floor then moves past that group, unless doing so would take the newest row or the active user
    request out of the tail; those cases keep the old ``head_end + 1`` floor. ``_compress_window``'s
    assistant/tool bridge before the active request obeys the same floor, so the two never disagree: when the floor
    sits on the active request, the summary merges into that row instead of the bridge emptying the window."""
    floor = head_end + 1
    newest = next(
        (i for i in range(len(messages) - 1, head_end - 1, -1) if compressor._is_context_summary_message(messages[i])), -1,
    )
    if newest < 0 or not all(map(compressor._is_context_summary_message, messages[head_end:max(cut_idx, newest + 1)])):
        return floor
    raised = compressor._align_boundary_forward(messages, newest + 2)
    last_user = compressor._find_last_user_message_idx(messages, newest + 1)
    return floor if raised >= len(messages) or 0 <= last_user < raised else raised


_SKILL_SAFETY_SUFFIX = f"\n\n{SKILL_SAFETY_RULE}"


def _skill_safety_suffix(override: str | None) -> str:
    if not isinstance(override, str):
        return _SKILL_SAFETY_SUFFIX
    # A YAML literal block normally ends in a newline. The carrier owns both separators.
    return f"\n\n{rule}" if (rule := override.rstrip()) else ""


def without_skill_safety_rule(content: str, override: str | None = None) -> str:
    """Peel attached copies of the stock or pinned rule, not arbitrary mentions of the profile's prose."""
    suffix = _skill_safety_suffix(override) or _SKILL_SAFETY_SUFFIX
    while content.endswith((_SKILL_SAFETY_SUFFIX, suffix)):
        content = content.removesuffix(suffix).removesuffix(_SKILL_SAFETY_SUFFIX)
    return content


def without_pruned_row_rules(
    rows: list[dict[str, Any]], override: str | None, marker_template: str | None,
) -> list[dict[str, Any]]:
    """Drop prune-only attachments before summarizing or moving them. Never edit live user/assistant prose."""
    from agent.context_compressor import _has_skill_pruned_marker, _rewritten

    result = list(rows)
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or row.get("role") != "tool":
            continue
        text = row.get("content")
        if isinstance(text, str):
            body = without_skill_safety_rule(text, override)
            if body != text and _has_skill_pruned_marker(body, marker_template):
                result[i] = _rewritten(row, body)
    return result


def with_skill_safety_rule(
    summary: str, head: list[dict[str, Any]], tail: list[dict[str, Any]],
    override: str | None = None, marker_template: str | None = None,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Move a kept prune-only stub's rule onto the handoff. The token-budget tail often keeps a stub the
    count-protected prune-only tail ruled. Only a surviving marker warrants an attachment."""
    from agent.context_compressor import _has_skill_pruned_marker
    from session_rules.turns import _content_text_for_contains

    head = without_pruned_row_rules(head, override, marker_template)
    tail = without_pruned_row_rules(tail, override, marker_template)
    summary = without_skill_safety_rule(summary, override)
    texts = (summary, *(_content_text_for_contains(m.get("content")) for m in (*head, *tail) if isinstance(m, dict)))
    # Legacy system prompts can already include the stock rule; leave those bytes alone.
    if override is None and any(SKILL_SAFETY_RULE in t for t in texts):
        return summary, head, tail
    if any(_has_skill_pruned_marker(t, marker_template) for t in texts):
        summary += _skill_safety_suffix(override)
    return summary, head, tail


def elide_keeping_skill_safety_rule(content: str, limit: int, override: str | None = None) -> str:
    """Reserve room for an attached rule when a long handoff is salvaged beside surviving marker rows."""
    from agent.compression_marker import ELISION_MARKER_MAX_LEN, elide
    from session_rules.turns import _SUMMARY_END_MARKER

    # The caller restores the end marker, even when removing it alone brings the body under the cap.
    content = content.rstrip().removesuffix(_SUMMARY_END_MARKER).rstrip()
    body = without_skill_safety_rule(content, override)
    suffix = _skill_safety_suffix(override) if body != content else ""
    if len(suffix) + ELISION_MARKER_MAX_LEN > limit:
        return elide(body + suffix, limit)
    return elide(body, limit - len(suffix)) + suffix


def _refresh_handoff_rule(row: dict[str, Any], override: str | None, suffix: str) -> tuple[dict[str, Any], bool]:
    """A prior handoff can share its row with live text or media. Replace only the rule just before its end."""
    from agent.context_compressor import _rewritten
    from session_rules.turns import _SUMMARY_END_MARKER, _part_text, _with_part_text

    content = row.get("content")
    parts = content if isinstance(content, list) else [content]
    for i, part in enumerate(parts):
        text = _part_text(part)
        if not isinstance(text, str):
            continue
        handoff, end, live = text.partition("\n\n" + _SUMMARY_END_MARKER)
        if not end:
            continue
        body = without_skill_safety_rule(handoff, override)
        if body == handoff:
            return row, False
        updated = body + suffix + end + live
        if updated == text:
            return row, True
        changed = _with_part_text(part, updated)
        if isinstance(content, list):
            changed = [*parts[:i], changed, *parts[i + 1:]]
        return _rewritten(row, changed), True
    return row, False


def with_pruned_row_skill_safety_rule(
    original: list[dict[str, Any]], pruned: list[dict[str, Any]],
    override: str | None = None, marker_template: str | None = None,
) -> list[dict[str, Any]]:
    """Keep one rule on an existing handoff or, without one, on the first ruled or newly pruned stub."""
    from agent.context_compressor import _has_skill_pruned_marker, _rewritten
    from session_rules.turns import is_compaction_summary_message

    rows = without_pruned_row_rules(pruned, override, marker_template)
    suffix = _skill_safety_suffix(override)
    stub = None
    for i, (before, row) in enumerate(zip(original, rows)):
        if not isinstance(row, dict) or row.get("role") == "system":
            continue
        content = row.get("content")
        if row.get("role") == "tool":
            if (stub is None and isinstance(content, str) and content != before.get("content")
                    and _has_skill_pruned_marker(content, marker_template)):
                stub = i
        elif is_compaction_summary_message(row):
            rows[i], carried = _refresh_handoff_rule(row, override, suffix)
            if carried:
                suffix = ""
    if suffix and stub is not None:
        rows[stub] = _rewritten(rows[stub], rows[stub]["content"] + suffix)
    return rows
