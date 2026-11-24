"""Wire-only audio replay. Raw containers and transcoded clips share one batch frontier."""
from __future__ import annotations

import logging
from functools import partial
from pathlib import Path
import re
from typing import Any, NamedTuple

from agent import media_input
from agent.audio_eviction_policy import audio_marker
from agent.audio_routing import _audio_part, _read_audio_bytes, supports_audio_format, supports_native_audio
from agent.image_replay import (
    _NOT_VISIBLE, _retained_unchanged, _row_text, _saved_videos, _with_clips,
    native_replay_part, replay_frontier, replay_newest_clips, trusted_clip_rows,
)

logger = logging.getLogger(__name__)
DEFAULT_REPLAY_RECENT_AUDIO = 3
_AUDIO_TYPES = frozenset({'audio', 'input_audio'})
_MARKER_RE = re.compile(r'\[audio(?: omitted: not kept in saved history)?\]')


def resolve_replay_recent_audio(cfg: dict) -> int:
    """Non-negative audio.replay_recent_audio (default 3, malformed values disable)."""
    audio = cfg.get('audio') if isinstance(cfg, dict) else None
    raw = audio.get('replay_recent_audio', DEFAULT_REPLAY_RECENT_AUDIO) if isinstance(audio, dict) else None
    if raw is None:
        return DEFAULT_REPLAY_RECENT_AUDIO
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
        return raw
    logger.warning('audio.replay_recent_audio=%r is not a non-negative integer; replay disabled', raw)
    return 0


def _retained_audio_part(ref: str) -> dict | None:
    """Never replay arbitrary paths, cross-profile paths, symlinks, or changed bytes."""
    from gateway.session_ingress_media import native_inputs_root
    path = Path(ref)
    try:
        root = native_inputs_root()
        if (not path.is_absolute() or path.parent.parent != root
                or path.parent.is_symlink() or path.is_symlink()
                or path.resolve().parent.parent != root
                or re.fullmatch(r'[0-9a-f]{64}', path.parent.name) is None):
            return None
        raw = _read_audio_bytes(path)
        if not _retained_unchanged(path, raw):
            return None
    except (ValueError, OSError):
        return None
    return _audio_part(raw, path)


def _prepared_part(ref: str, *, saved: str) -> dict | None:
    if not _retained_unchanged(Path(ref)):
        return None
    try:
        clip = media_input.prepare_audio(ref)
    except (media_input.MediaUnavailable, OSError):
        return None
    return clip.parts[0] if clip.hint == saved else None


def _restore(agent, hint: re.Match[str], model: str) -> dict | None:
    ref = hint['path']
    if hint['duration'] is not None:
        # The retained source can be a container the wire cannot take: prepare_audio converts it.
        load = partial(_prepared_part, saved=hint[0])
    elif not model or supports_audio_format(model, Path(ref).suffix):
        load = _retained_audio_part
    else:
        return None
    return native_replay_part(agent, 'Audio', ref, load, saved=hint[0])


def _body(content):
    return content.get('content') if isinstance(content, dict) and content.get('_multimodal') else content


def _live_slots(content) -> int:
    if not isinstance(content, list):
        return 0
    group = None
    count = 0
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get('type') == 'text':
            group = media_input.video_group_path(part)
        elif not group and part.get('type') in _AUDIO_TYPES:
            count += 1
    return count


def _saved_audio(content, allowed):
    text = _row_text(content)
    hints = list(media_input._AUDIO_HINT_RE.finditer(text))
    if not hints or (allowed is not None and any(h['path'] not in allowed for h in hints)):
        return []
    lines = text.split('\n')
    # A text-only video route may still have unresolved soundtrack markers.
    soundtracks = {end - 1 for _, end, _ in _saved_videos(lines)}
    markers = [i for i, line in enumerate(lines) if i not in soundtracks and _MARKER_RE.fullmatch(line)]
    return list(zip(markers, hints)) if len(markers) == len(hints) else []


def replay_recent_audio(api_messages: list[dict[str, Any]], keep: int, *, agent, replay_users: bool = True, model: str = '') -> int:
    """Reattach only admitted user clips and paired audio_listen results on the wire copy."""
    slots, rows = 0, []
    for msg, allowed in trusted_clip_rows(agent, api_messages, 'audio_listen'):
        content = _body(msg.get('content'))
        clips = _saved_audio(content, allowed)
        if clips:
            rows.append((msg, content, clips, slots))
        slots += len(clips) + _live_slots(content)
    frontier = replay_frontier(slots, keep) if keep > 0 else slots
    attached = 0
    for msg, content, clips, slot in rows:
        user = msg['role'] == 'user'
        if user and not replay_users:
            continue
        replacements = []
        for index, (line, hint) in enumerate(clips, slot):
            audio = _restore(agent, hint, model) if index >= frontier else None
            if audio:
                attached += 1
            elif not user:
                continue
            replacements.append((line, line + 1, [audio or audio_marker(_NOT_VISIBLE, hint['path'])]))
        if replacements:
            msg['content'] = _with_clips(content, replacements)
    return attached


class AudioWindow(NamedTuple):
    keep: int
    replay_users: bool
    native: bool


def turn_audio_window(agent: Any) -> AudioWindow:
    """Freeze config for one admitted turn, but re-evaluate on a fallback/model switch."""
    provider, model = getattr(agent, 'provider', '') or '', getattr(agent, 'model', '') or ''
    requested = getattr(agent, 'requested_provider', '') or ''
    base_url, mode = getattr(agent, 'base_url', '') or '', getattr(agent, 'api_mode', '') or ''
    key = (getattr(agent, '_current_turn_timestamp', None), provider, model, base_url, requested, mode)
    cached = getattr(agent, '_audio_replay_window', None)
    if cached is not None and cached[0] == key:
        return cached[1]
    from hermes_cli.config import load_config_readonly
    cfg = load_config_readonly()
    users = media_input.decide_media_input_mode(
        'audio', provider, model, cfg, requested_provider=requested, api_mode=mode, base_url=base_url) == 'native'
    # Inbound STT preference does not override an explicit audio_listen request.
    native = users or supports_native_audio(provider, model, cfg, requested_provider=requested)
    window = AudioWindow(resolve_replay_recent_audio(cfg), users, native)
    agent._audio_replay_window = (key, window)
    return window


def replay_for_agent(agent: Any, api_messages: list[dict[str, Any]]) -> None:
    """Rebuild frame groups first, then replay audio and fence unsupported live containers."""
    replay_newest_clips(agent, api_messages)
    model = getattr(agent, 'model', '')
    window = turn_audio_window(agent)
    texts = (_row_text(_body(msg.get('content'))) for msg in api_messages if msg.get('role') in {'user', 'tool'})
    if window.native and any('[Audio attached at:' in text and '[audio' in text for text in texts):
        replay_recent_audio(api_messages, window.keep, agent=agent, replay_users=window.replay_users, model=model)
    for msg in api_messages:
        content = msg.get('content')
        if msg.get('role') == 'user' and isinstance(content, list):
            msg['content'] = [
                {'type': 'text', 'text': '[audio]'}
                if (isinstance(p, dict) and p.get('type') in _AUDIO_TYPES
                    and (not window.native or not supports_audio_format(model, p.get('input_audio', {}).get('format', ''))))
                else p for p in content]
