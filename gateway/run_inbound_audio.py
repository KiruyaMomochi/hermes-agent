"""Voice-note admission into the shared native-media pipeline."""
from __future__ import annotations

from pathlib import Path

from agent.audio_routing import native_audio_path_eligible


def event_audio_paths(event) -> list[str]:
    """Voice notes with missing/octet-stream MIME still carry native audio."""
    from gateway.run import _event_media_is_audio, _event_media_is_stt_input
    return [path for i, path in enumerate(event.media_urls or [])
            if _event_media_is_audio(event, i) or _event_media_is_stt_input(event, i)]


def native_audio_event(runner, event, session_key: str) -> bool:
    """Use exactly the upcoming turn's shared media decision, including text mode."""
    paths = event_audio_paths(event)
    if not paths:
        return False
    audio_mode, _, gemini_native = runner._decide_media_input_modes(source=event.source, session_key=session_key)
    # A clip the Gemini-native read would refuse keeps the voice note on STT.
    if 'audio' in gemini_native and not all(native_audio_path_eligible(Path(path)) for path in paths):
        return False
    return audio_mode == 'native'
