"""Conservative native audio routing and bounded, fail-closed attachment reads."""
from __future__ import annotations

import base64
import os
from pathlib import Path
import re
import stat
from typing import Any

from agent import file_safety

MAX_AUDIO_BYTES = 20 * 1024 * 1024
_AUDIO_FORMATS = frozenset({'ogg', 'opus', 'mp3', 'wav', 'm4a', 'flac', 'aac', 'webm'})


def _known_audio_slug(provider: str, model: str) -> bool:
    """Known audio families on native or OpenAI-compatible routes; never Claude."""
    route = (provider or '').strip().lower()
    name = (model or '').strip().lower()
    if not route or 'claude' in name or route in {'anthropic', 'bedrock', 'moa'}:
        return False
    # Publisher-qualified Vertex and router identifiers share the terminal model slug.
    slug = name.rsplit('/', 1)[-1]
    if {'tts', 'image', 'embedding'} & set(slug.split('-')):
        return False
    gemini = slug.startswith('gemini-') and not slug.startswith(('gemini-1.0', 'gemini-pro-vision'))
    openai = re.fullmatch(r'(?:gpt-4o(?:-mini)?-audio-preview|gpt-audio(?:-mini)?)(?:-\d{4}-\d{2}-\d{2})?', slug)
    return bool(gemini or openai)


def supports_native_audio(provider: str, model: str, cfg: dict | None = None, *, requested_provider: str = '') -> bool:
    """The one audio capability answer for admission, send, replay and audio_listen.

    Config ``supports_audio`` and the catalog decide when they know the route; the slug rule
    covers routes neither describes (a custom proxy serving ``gemini/...``).
    """
    from agent.media_input import lookup_supports_audio
    if cfg is None:
        from hermes_cli.config import load_config_readonly
        cfg = load_config_readonly()
    verdict = lookup_supports_audio(provider, model, cfg, requested_provider=requested_provider)
    return verdict if verdict is not None else _known_audio_slug(provider, model)


def supports_audio_format(model: str, suffix: str) -> bool:
    """Gemini accepts the supported containers; OpenAI audio input accepts WAV/MP3."""
    format_ = suffix.lower().lstrip('.')
    slug = (model or '').lower().rsplit('/', 1)[-1]
    return format_ in (_AUDIO_FORMATS if slug.startswith('gemini-') else {'wav', 'mp3'})


def _check_audio_path(path: Path) -> None:
    """Container, read guard and regular-file checks shared by preflight and reads; raises ValueError."""
    if path.suffix.lower().lstrip('.') not in _AUDIO_FORMATS:
        raise ValueError('Unsupported audio format')
    file_safety.raise_if_read_blocked(str(path))
    if not path.is_file():
        raise ValueError('Audio attachment is not a regular file')


def native_audio_path_eligible(path: Path) -> bool:
    """Preflight before a Gemini voice note bypasses STT; the attachment read stays bounded."""
    try:
        _check_audio_path(path)
        return 0 < path.stat().st_size <= MAX_AUDIO_BYTES
    except (ValueError, OSError):
        return False


def _read_audio_bytes(path: Path) -> bytes:
    """Read a regular audio file with the safety guard and a hard allocation ceiling."""
    _check_audio_path(path)
    with path.open('rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_AUDIO_BYTES:
            raise ValueError('Audio attachment must be a regular file at most 20 MiB')
        raw = stream.read(MAX_AUDIO_BYTES + 1)
    if not raw or len(raw) > MAX_AUDIO_BYTES:
        raise ValueError('Audio attachment is empty or exceeds 20 MiB')
    return raw


def _audio_part(raw: bytes, path: Path) -> dict[str, Any]:
    """Encode already-validated bytes (replay hashes these exact bytes)."""
    return {'type': 'input_audio', 'input_audio': {
        'data': base64.b64encode(raw).decode('ascii'), 'format': path.suffix.lower().lstrip('.')}}


def audio_file_part(path: Path) -> dict[str, Any]:
    """OpenAI input_audio part; invalid/blocked files raise ValueError or OSError."""
    return _audio_part(_read_audio_bytes(path), path)
