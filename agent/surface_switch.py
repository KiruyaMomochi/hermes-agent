"""Surface switch without a prompt rebuild (#104414).

A surface switch (desktop <-> TUI, a session resumed under a different host) changes only which
interface renders the reply, but the surface guidance and the ``Platform:`` trailer are embedded
in the persisted system prompt.  Rebuilding for it diverged the prompt within its first blocks,
so the ENTIRE request behind it re-prefilled — a 220K-token session came back at a 1% cache hit.
The stored bytes are therefore kept and the CURRENT surface's guidance is delivered on the
per-turn user-message channel instead: that lands after the cached prefix and is stamped into
the byte-stable ``api_content`` sidecar so later turns replay it unchanged.  The prompt itself
converges at the next rebuild boundary (compaction).
"""
from __future__ import annotations

import logging
from typing import Any, List, Optional

from session_rules.turns import flatten_message_text
from agent.prompt_builder import prompt_label_variants, runtime_environment_markers

logger = logging.getLogger("run_agent")

_SURFACE_SWITCH_NOTE_PREFIX = "[System: This conversation is now being answered on a different interface: "
# Closes the surface name in the note; platform names are free-form for plugin platforms, so the
# terminator (not ".") delimits the parse.
_SURFACE_NAME_END = " — any earlier interface guidance"
_HUD_SURFACE_SWITCH_FORMAT = ("[Surface // active interface: ", "] Earlier interface guidance")


def _surface_switch_formats() -> tuple[tuple[str, str], ...]:
    from tools.notice_text import notice_text
    formats: list[tuple[str, str]] = []
    template = notice_text("surface.switched")
    if isinstance(template, str) and "{surface}" in template:
        prefix, _, rest = template.partition("{surface}")
        end = rest.partition("{")[0]
        if prefix and (end or not rest):
            formats.append((prefix, end))
    for pair in ((_SURFACE_SWITCH_NOTE_PREFIX, _SURFACE_NAME_END), _HUD_SURFACE_SWITCH_FORMAT):
        if pair not in formats:
            formats.append(pair)
    return tuple(formats)


def split_runtime_boundary(prompt: str) -> tuple:
    """``(identity, runtime_marker, runtime)`` of a persisted prompt.  Legacy prose may quote
    the runtime heading, but only the new renderer ENDS in the boundary; when the marker is
    empty the whole prompt is identity.  The configured markers are tried first, then the
    built-in ones, so prompts persisted before a ``prompt_overrides.yaml`` change still split."""
    for heading, end in runtime_environment_markers():
        # The pairs may share an end marker (only the heading overridden): a pair whose heading
        # is absent must not claim the prompt, or an older prompt loses its identity portion.
        if prompt.endswith(end) and (parts := prompt.rpartition(f"\n\n{heading}\n\n"))[1]:
            return parts
    return (prompt, "", "")


def match_prompt_label(line: str, label: str) -> Optional[tuple]:
    """``(prefix, value)`` when *line* is a ``<label>: value`` line for canonical *label*, in any
    label it may have been rendered with (configured or built-in).  Longer prefixes win, so a
    label that extends another never reads the wrong line; one match per line."""
    for variant in sorted(prompt_label_variants(label), key=len, reverse=True):
        prefix = f"{variant}:"
        if line.startswith(prefix):
            return prefix, line[len(prefix):].strip()
    return None


def trailer_bounds(prompt: str) -> tuple:
    """``(start, end)`` offsets of the identity trailer (timestamp + ``Label: value`` lines): the
    last paragraph before the runtime block.  Earlier prose (memory, context files, plugins) and
    the runtime block itself are outside it."""
    identity = split_runtime_boundary(prompt)[0]
    cut = identity.rfind("\n\n")
    return (cut + 2 if cut >= 0 else 0), len(identity)


def runtime_host_value(prompt: str, label: str) -> str:
    """``Label: value`` from the host lines of a persisted prompt (``Current working directory``);
    new prompts delimit runtime hints, legacy prompts put them before context.  "" when absent.
    *label* is the canonical English name; overridden labels are matched too."""
    _identity, runtime_marker, runtime = split_runtime_boundary(prompt)
    host_lines = (runtime.split("\n\n", 1)[0] if runtime_marker else prompt).splitlines()
    for idx, line in enumerate(host_lines):
        if match_prompt_label(line, "User home directory"):
            for candidate in host_lines[idx + 1: idx + 4]:
                if found := match_prompt_label(candidate, label):
                    return found[1]
    return ""


def identity_line_value(prompt: str, label: str) -> str:
    """``Label: value`` from the trailer paragraph that ends the identity portion (the final
    runtime block is embedder prose, never identity).  Memory, context files and plugin prose
    come earlier and may hold ``Label:`` lines of their own; they are never read as identity,
    even when the trailer omits the label because its value is empty.  *label* is the canonical
    English name; an overridden label is matched too."""
    start, end = trailer_bounds(prompt)
    matches = [found[1] for line in prompt[start:end].splitlines() if (found := match_prompt_label(line, label))]
    return matches[-1] if matches else ""


def _last_announced_surface(conversation_history: Any) -> str:
    """The surface named by the NEWEST switch note in the transcript ("" when none).

    Once a switch has been announced, that note — not the stored prompt's ``Platform:`` trailer —
    is the last thing the model was told it runs on.  Reading it back is also what keeps a fresh
    AIAgent per turn (the gateway shape) from stacking one copy of the note per turn."""
    # One tool-heavy turn can push the only notice outside a fixed row window.
    formats = _surface_switch_formats()
    for msg in reversed(conversation_history or []):
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        # Image turns carry the note in a text part, replayed as plain text without a sidecar.
        text = msg.get("api_content")
        if not isinstance(text, str) or not text:
            text = flatten_message_text(msg.get("content"))
        candidates = [
            (pos, prefix, end)
            for prefix, end in formats
            if (pos := text.rfind(prefix)) >= 0 and end in text[pos + len(prefix):]
        ]
        if candidates:
            start, prefix, end = max(candidates, key=lambda item: (item[0], len(item[2])))
            return text[start + len(prefix):].partition(end or "\n")[0].strip()
    return ""


def note_inert_pinned_tools(agent: Any, built_for_this_surface: list[str]) -> None:
    """Name, at the end of the staged note, the pinned tools THIS surface did not build.

    The freeze keeps a previous surface's tools on the wire deliberately — removing them is the one
    thing that would still re-prefill the request behind the preserved prompt — so the model has
    to be TOLD they are inert here, or it plans around a ``focus_pane`` a terminal turn can only
    answer with ``tool_error("desktop only")``."""
    from agent.tool_snapshot import agent_tool_names
    surface_names = set(built_for_this_surface)
    inert = [name for name in agent_tool_names(agent) if name not in surface_names]
    note = getattr(agent, "_surface_switch_note", "") or ""
    if not inert or not note:
        return
    from tools.notice_text import render_notice
    agent._surface_switch_note = note + "\n" + render_notice("surface.inert_tools", tools=", ".join(inert))


def stage_turn_reply_surface(agent: Any, prompt: str | None, conversation_history: Any) -> None:
    """A warm gateway agent can change viewers without a prompt restore. Don't replace a
    cold restore's note: it may also name pinned tools unavailable on this interface."""
    if not isinstance(getattr(agent, "_reply_surface", None), str):
        return
    if prompt and not getattr(agent, "_surface_switch_note", None):
        stage_surface_switch_note(agent, prompt, conversation_history)
    agent._reply_surface = None


def stage_surface_switch_note(agent: Any, prompt: str, conversation_history: Any) -> bool:
    """Stage a one-shot correction when the request would otherwise misdescribe the surface.

    Compares the runtime surface against what the model was last told — the newest switch note
    if one exists, else ``prompt``'s own ``Platform:`` trailer.  Consulting the note matters in
    both directions: switching BACK to the prompt's surface (desktop -> tui -> desktop) leaves the
    trailer agreeing with the runtime while a stale note still says otherwise, and a rebuild for
    an unrelated reason (a model switch) refreshes the prompt but not that note.  The full surface
    guidance is attached only when the prompt itself is out of date; otherwise the note just
    retires the stale one.  Returns whether it staged.

    MoA and codex_app_server turns never stamp the ``api_content`` sidecar, so the note could not
    be read back and would be re-sent every turn; those modes keep the stored prompt and skip the
    note entirely."""
    if getattr(agent, "provider", None) == "moa" or getattr(agent, "api_mode", None) == "codex_app_server":
        return False
    reply = getattr(agent, "_reply_surface", None)
    # A spoken reply can carry an ordinary client stamp. Don't tell it to read out
    # file paths or consume the switch the next typed turn still needs.
    if isinstance(reply, str) and getattr(agent, "_spoken_reply_pending", False) is True:
        return False
    current = reply if isinstance(reply, str) else str(getattr(agent, "platform", "") or "").strip()
    if not current:
        return False
    described = identity_line_value(prompt, "Platform")
    told = _last_announced_surface(conversation_history) or described
    if not told or told == current:
        return False
    from agent.system_prompt import platform_hint
    hint = platform_hint(agent, reply_surface=current) if described != current else ""
    from tools.notice_text import render_notice
    where = "the guidance below" if hint else "the interface section in the system prompt above"
    note = render_notice("surface.switched", surface=current, where=where)
    agent._surface_switch_note = f"{note}\n{hint}" if hint else note
    logger.info(
        "Session %s switched surface %s -> %s; keeping the stored system prompt and delivering "
        "the new surface guidance as a turn note (prefix cache preserved).",
        agent.session_id, told, current,
    )
    return True
