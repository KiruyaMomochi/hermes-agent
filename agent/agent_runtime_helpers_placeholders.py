"""Interrupt placeholder wording substituted into empty non-final wire rows.

Split out of ``agent/agent_runtime_helpers.py`` (code-health size ratchet); a leaf module with no
imports so every reader (runtime helpers, turn prep, the conversation loop) can import it directly.
"""

# Placeholder for an empty non-final message the provider would reject. This is the single source of
# the wording: every healing path imports it from here, so healed transcripts read consistently.
#
# Wording matters: this text is substituted into an assistant row's ``content`` on the wire copy
# (``fill_empty_non_final_wire_payload``, ``repair_empty_non_final_messages``, and the projection in
# ``run_conversation``), so the model reads it as something IT said. A short natural-language phrase
# in that position gets echoed verbatim — a clean ``finish_reason=stop`` turn answering an ordinary
# instruction with just the placeholder (#132949, and #81841 for the same hazard on the scaffold).
# Keep it a structural label the model has no conversational reason to reproduce, never prose.
_INTERRUPTED_PLACEHOLDER = "[interrupt: no assistant output for this turn]"

# Profile-local HUD label; kept recognized alongside the default when closing interrupted turns.
_HUD_INTERRUPTED_PLACEHOLDER = "[Interrupt // no assistant output]"

# These older phrases (#81841, #132949) can be echoed as assistant speech on replay.
_LEGACY_INTERRUPT_SCAFFOLD = "[This response was interrupted by a user correction.]"
_LEGACY_INTERRUPTED_PLACEHOLDER = "[response interrupted]"


def interrupted_placeholder() -> str:
    """Resolve the active placeholder wording (built-in default unless overridden by the profile)."""
    from tools.notice_text import notice_text
    return notice_text("interrupt.no_output")


def hidden_interrupt_placeholder_row() -> dict:
    """A fresh assistant row that is invisible in transcripts but carries the placeholder as its
    non-empty ``api_content``, so the pre-call sanitizer does not re-heal it every call (#88955)."""
    return {"role": "assistant", "content": "", "display_kind": "hidden", "api_content": interrupted_placeholder()}
