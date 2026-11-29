"""Stateless native video input; unsupported or oversized media remains a path note."""
from __future__ import annotations

import base64
import os
from pathlib import Path
import re
import stat

from agent import file_safety

MAX_VIDEO_BYTES = 20 * 1024 * 1024
VIDEO_MIMES = {
    '.mp4': 'video/mp4', '.webm': 'video/webm', '.mov': 'video/mov',
    '.avi': 'video/avi',
    '.mpeg': 'video/mpeg', '.mpg': 'video/mpeg', '.m4v': 'video/mp4',
    '.3gp': 'video/3gpp',
}


# The token after ``gemini-`` is a whole version (``2.5``, ``4``) or a name (``helium``, ``exp``).
# gemini_version() reads only a leading digit run, so it alone would take ``gemini-2.5garbage`` as 2.5.
_GEMINI_ID_SHAPE = re.compile(r'^gemini-(?:\d+(?:\.\d+)?(?:-|$)|[a-z])')


def supports_native_video(provider: str, model: str, base_url: str = '') -> bool:
    """Gemini 2.5+ (unversioned Gemini 4+ ids such as ``gemini-helium`` included), on any native
    Gemini route including custom proxies; never Codex/Claude."""
    from agent.gemini_model_family import gemini_version
    from agent.gemini_urls import is_native_gemini_route
    slug = (model or '').lower().rsplit('/', 1)[-1]
    return bool(is_native_gemini_route(base_url, provider)
                and _GEMINI_ID_SHAPE.match(slug)
                and gemini_version(slug) >= (2, 5)
                and not {'tts', 'image', 'embedding'} & set(slug.split('-')))


def read_video_bytes(path: Path) -> bytes:
    """Guarded regular-file read with a hard allocation limit."""
    if path.suffix.lower() not in VIDEO_MIMES:
        raise ValueError('Unsupported video format')
    file_safety.raise_if_read_blocked(str(path))
    if not path.is_file():
        raise ValueError('Video is not a regular file')
    flags = os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_NOFOLLOW', 0)
    with os.fdopen(os.open(path, flags), 'rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_VIDEO_BYTES:
            raise ValueError('Video must be nonempty and at most 20 MiB')
        raw = stream.read(MAX_VIDEO_BYTES + 1)
    if not raw or len(raw) > MAX_VIDEO_BYTES:
        raise ValueError('Video is empty or exceeds 20 MiB')
    return raw


def video_part(raw: bytes, path: Path) -> dict:
    """The existing video_url data-URL carrier is translated to Gemini inlineData."""
    return {'type': 'video_url', 'video_url': {'url':
        f'data:{VIDEO_MIMES[path.suffix.lower()]};base64,' + base64.b64encode(raw).decode('ascii')}}


def build_video_parts(text: str, paths: list[str], *, native: bool) -> list[dict]:
    """Attach readable videos, otherwise keep explicit local-file guidance."""
    from agent.prompt_builder import VIDEO_ONLY_CAPTION
    attached, notes = [], []
    for ref in paths:
        try:
            if not native:
                raise ValueError('Native video unavailable')
            attached.append(video_part(read_video_bytes(Path(ref)), Path(ref)))
            notes.append(f'[Video attached at: {ref}]')
        except (ValueError, OSError):
            notes.append(f'[Video saved at: {ref}; content not inlined. Inspect locally with ffmpeg or a media tool.]')
    caption = (text or '').strip() or VIDEO_ONLY_CAPTION
    return [{'type': 'text', 'text': caption + '\n\n' + '\n'.join(notes)}, *attached]
