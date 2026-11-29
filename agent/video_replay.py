"""Wire-only video aging, shared across live and database-rebuilt histories."""
from __future__ import annotations

from pathlib import Path
import re

from agent.image_replay import _retained_unchanged, native_replay_part, trusted_clip_rows
from agent.video_routing import read_video_bytes, supports_native_video, video_part
from session_rules.turns import user_originated_turn_view

_HINT = re.compile(r'^\[Video attached at: (.+)\]$', re.MULTILINE)
_MARKER = re.compile(r'^\[video\]$', re.MULTILINE)


def _retained_part(ref: str) -> dict | None:
    from gateway.session_ingress_media import native_inputs_root
    path = Path(ref)
    try:
        root = native_inputs_root()
        if (not path.is_absolute() or path.parent.parent != root
                or path.is_symlink() or path.parent.is_symlink()
                or path.resolve().parent.parent != root
                or re.fullmatch(r'[0-9a-f]{64}', path.parent.name) is None):
            return None
        raw = read_video_bytes(path)
        return video_part(raw, path) if _retained_unchanged(path, raw) else None
    except (ValueError, OSError):
        return None


def _window(agent) -> int:
    from hermes_cli.config import load_config_readonly
    key = getattr(agent, '_current_turn_timestamp', None)
    cached = getattr(agent, '_video_replay_window', None)
    if cached is not None and cached[0] == key:
        return cached[1]
    section = load_config_readonly().get('video') or {}
    value = section.get('replay_user_turns', 5) if isinstance(section, dict) else 0
    value = value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0
    agent._video_replay_window = (key, value)
    return value


def _is_text(part) -> bool:
    return isinstance(part, dict) and part.get('type') == 'text' and isinstance(part.get('text'), str)


def _project_row(content) -> tuple[list, list[str], int]:
    if isinstance(content, dict) and content.get('_multimodal') is True:
        content = content.get('content')
    if isinstance(content, str):
        content = [{'type': 'text', 'text': content}]
    if not isinstance(content, list):
        return [], [], 0
    merged = []
    for part in content:
        if isinstance(part, dict) and part.get('type') == 'video_url':
            part = {'type': 'text', 'text': '[video]'}
        # Match durable_content's newline projection, leaving other media untouched.
        if merged and _is_text(part) and _is_text(merged[-1]):
            merged[-1] = {'type': 'text', 'text': merged[-1]['text'] + '\n' + part['text']}
        else:
            merged.append(part)
    text = '\n'.join(p['text'] for p in merged if _is_text(p))
    hints, count = _HINT.findall(text), len(_MARKER.findall(text))
    return merged, hints if len(hints) == count else [], count


def _attach_last(parts: list, count: int, attachment: dict) -> list:
    rebuilt = []
    for part in parts:
        markers = list(_MARKER.finditer(part['text'])) if _is_text(part) else []
        if not markers or count > len(markers):
            count -= len(markers)
            rebuilt.append(part)
            continue
        text, marker = part['text'], markers[-1]
        before = text[:marker.start()].removesuffix('\n')
        after = text[marker.end():].removeprefix('\n')
        if before:
            rebuilt.append({'type': 'text', 'text': before})
        rebuilt.append(attachment)
        if after:
            rebuilt.append({'type': 'text', 'text': after})
    return rebuilt


def replay_for_agent(agent, messages: list[dict]) -> None:
    """Keep the newest video for five human follow-ups; zero keeps this turn only.

    Project live bytes to persistence's SAME markers before reconstruction, so
    expiration and model switches affect only the wire copy, never canonical history.
    Run before synthetic audio-delivery rows are introduced on compatibility routes.
    """
    trusted = None
    latest, turn = None, 0
    for msg in messages:
        if user_originated_turn_view(msg) is not None:
            turn += 1
        if msg.get('role') not in {'user', 'tool', 'function'}:
            continue
        content = msg.get('content')
        parts, hints, count = _project_row(content)
        if count:
            if trusted is None:
                trusted = {id(m): paths for m, paths in trusted_clip_rows(agent, messages, 'video_analyze')}
            if isinstance(content, (list, dict)):
                msg['content'] = parts
            raw = content.get('content') if isinstance(content, dict) else content
            live = [p for p in raw if isinstance(p, dict) and p.get('type') == 'video_url'] if isinstance(raw, list) else []
            allowed = trusted.get(id(msg), ())
            # A live upload already has its bytes. Only admission or a paired tool may open a path.
            upload = live[-1] if msg.get('role') == 'user' and len(live) == count else None
            if hints and (upload or allowed is None or hints[-1] in allowed):
                latest = (msg, parts, hints, turn, count, upload)
    if latest is None or not supports_native_video(getattr(agent, 'provider', ''), getattr(agent, 'model', ''), getattr(agent, 'base_url', '')):
        return
    msg, parts, hints, born, count, live = latest
    if hints and turn - born <= _window(agent):
        attachment = live or native_replay_part(agent, 'Video', hints[-1], _retained_part)
        if attachment is not None:
            msg['content'] = _attach_last(parts, count, attachment)
