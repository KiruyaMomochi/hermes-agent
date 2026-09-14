"""Shared Anthropic prior-turn thinking retention policy.

Anthropic preserves and bills prior assistant thinking on Opus 4.5+, Sonnet
4.6+ and Haiku 5.5+ (plus the newer Fable/Mythos families). Older models
accept replayed blocks but strip them server-side. Server-side retention is
distinct from wire accounting: our converter sends intact historical blocks
on every Anthropic Messages endpoint and model, and accounting charges them
until the server rejects them.

Unknown or future Claude ids default to keep: replaying a block the API
strips costs nothing, while stripping on a model that keeps it rewrites the
cached prefix on every call. Only the known last-turn-only generations
(Claude 3, Haiku < 5.5, Opus < 4.5, Sonnet < 4.6) strip. Non-Claude ids never keep.
"""

from __future__ import annotations

import re
from typing import Any


_CLAUDE_VERSION_RE = re.compile(
    # Semantic minors are short version components. Snapshot dates such as
    # claude-opus-4-20250514 must remain 4.0 rather than becoming 4.20250514.
    r"claude[-_.](opus|sonnet|haiku|fable|mythos)[-_.](\d+)(?:[-_.](\d{1,2})(?=$|[-_.]))?",
    re.IGNORECASE,
)
# Claude 3.x ids put the family after the version (claude-3-5-haiku); 4+ ids are version-gated below.
_LAST_TURN_ONLY_RE = re.compile(r"claude[-_.]?3(?!\d)", re.IGNORECASE)
_KEEP_ALL_FROM = {"opus": (4, 5), "sonnet": (4, 6), "haiku": (5, 5)}


def claude_family_version(model: Any) -> tuple[str, tuple[int, int]] | None:
    if not isinstance(model, str):
        return None
    match = _CLAUDE_VERSION_RE.search(model.strip())
    if not match:
        return None
    family = match.group(1).lower()
    major = int(match.group(2))
    minor = int(match.group(3) or 0)
    return family, (major, minor)


def model_preserves_prior_thinking(model: Any) -> bool:
    """Whether Anthropic keeps prior assistant thinking in model-visible context."""
    if not isinstance(model, str) or "claude" not in model.lower() or _LAST_TURN_ONLY_RE.search(model):
        return False
    parsed = claude_family_version(model)
    if parsed is None:
        return True
    family, version = parsed
    return version >= _KEEP_ALL_FROM.get(family, (5, 0))


def native_anthropic_preserves_prior_thinking(base_url: Any, model: Any) -> bool:
    """Price historical carriers on every Anthropic Messages route, just as conversion replays them.

    This is wire accounting, not a prediction of server-side retention or billing. Model aliases,
    older Claude generations and custom relays all send intact blocks; rejected blocks are removed
    separately by ``anthropic_thinking_replay`` before estimation and request conversion.
    """
    return True
