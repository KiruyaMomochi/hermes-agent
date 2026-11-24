"""Native audio admission contracts."""

import base64
from types import SimpleNamespace
import wave

import pytest


def test_audio_attachment_is_bounded_and_guarded(tmp_path, monkeypatch):
    from agent.audio_routing import audio_file_part
    path = tmp_path / 'voice.ogg'
    path.write_bytes(b'OggSvoice')
    part = audio_file_part(path)
    assert part == {'type': 'input_audio', 'input_audio': {
        'data': base64.b64encode(b'OggSvoice').decode(), 'format': 'ogg'}}
    def blocked(_path):
        raise ValueError('read blocked')
    monkeypatch.setattr('agent.file_safety.raise_if_read_blocked', blocked)
    with pytest.raises(ValueError):
        audio_file_part(path)


@pytest.mark.parametrize('provider,model,native', [
    ('gemini', 'gemini-2.5-flash', True),
    ('gemini', 'gemini/gemini-4-carbon', True),
    ('custom', 'gemini/gemini-4-argon', True),
    ('custom', 'gemini-4-neon', True),
    ('gemini', 'gemini-4-hydrogen', True),
    ('gemini', 'gemini-pro-latest', True),
    ('vertex', 'gemini-3.8-flash', True),
    ('vertex', 'publishers/google/models/gemini-3-pro-preview', True),
    ('openrouter', 'google/gemini-2.5-pro', True),
    ('custom:relay', 'gemini-2.0-flash', True),
    ('openai', 'gpt-4o-audio-preview', True),
    ('openai', 'gpt-audio-mini', True),
    ('anthropic', 'gemini-2.5-pro', False),
    ('openrouter', 'anthropic/claude-sonnet-4', False),
    ('openai', 'gpt-4o', False),
    ('gemini', 'gemini-embedding-001', False),
    ('gemini', 'gemini-2.5-flash-preview-tts', False),
    ('gemini', 'gemini-2.5-flash-image', False),
    ('custom', 'not-gemini-2.5-pro', False),
])
def test_capability_follows_catalog_then_slug(provider, model, native):
    from agent.audio_routing import supports_native_audio
    assert supports_native_audio(provider, model, {}) is native


def test_uncatalogued_gemini_proxy_is_one_decision_from_listen_to_send(monkeypatch):
    """``audio_listen``/replay and the send seam agree on a proxy the catalog does not know."""
    from agent.audio_eviction_policy import prepare_audio_for_route
    from agent.audio_routing import supports_native_audio
    from agent.media_input import decide_media_input_mode
    cfg = {'agent': {'audio_input_mode': 'auto'}}
    monkeypatch.setattr('hermes_cli.config.load_config', lambda: cfg)
    monkeypatch.setattr('hermes_cli.config.load_config_readonly', lambda: cfg)
    agent = SimpleNamespace(provider='bifrost', model='gemini/gemini-4-hydrogen', api_mode='chat_completions',
                            base_url='http://127.0.0.1:8080/v1')
    assert supports_native_audio(agent.provider, agent.model)
    assert decide_media_input_mode('audio', agent.provider, agent.model, cfg, api_mode=agent.api_mode,
                                   base_url=agent.base_url) == 'native'
    part = {'type': 'input_audio', 'input_audio': {'data': 'YWJj', 'format': 'mp3'}}
    messages = [{'role': 'user', 'content': [{'type': 'text', 'text': 'Listen'}, part]}]
    assert prepare_audio_for_route(agent, messages)[0]['content'][-1] == part


def test_configured_capability_overrides_the_slug_rule():
    from agent.audio_routing import supports_native_audio
    cfg = {'model': {'provider': 'gemini', 'default': 'gemini-4-hydrogen', 'supports_audio': False}}
    assert not supports_native_audio('gemini', 'gemini-4-hydrogen', cfg)


@pytest.mark.parametrize('suffix', ['ogg', 'opus', 'mp3', 'wav', 'm4a', 'flac', 'aac', 'webm'])
def test_supported_file_formats(tmp_path, suffix):
    from agent.audio_routing import audio_file_part
    path = tmp_path / f'voice.{suffix}'
    path.write_bytes(b'audio')
    assert audio_file_part(path)['input_audio']['format'] == suffix


def test_oversized_empty_and_unknown_files_are_rejected(tmp_path):
    from agent.audio_routing import MAX_AUDIO_BYTES, audio_file_part, native_audio_path_eligible
    path = tmp_path / 'large.wav'
    with path.open('wb') as stream:
        stream.truncate(MAX_AUDIO_BYTES + 1)
    with pytest.raises(ValueError):
        audio_file_part(path)
    assert not native_audio_path_eligible(path)
    path.write_bytes(b'')
    with pytest.raises(ValueError):
        audio_file_part(path)
    assert not native_audio_path_eligible(path)
    unknown = tmp_path / 'voice.txt'
    unknown.write_bytes(b'audio')
    with pytest.raises(ValueError):
        audio_file_part(unknown)
    assert not native_audio_path_eligible(unknown)


def _wav(path):
    with wave.open(str(path), 'wb') as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(8000)
        output.writeframes(b'\x00\x00' * 800)
    return path


@pytest.mark.parametrize('gemini_native', [(), ('audio',)])
def test_captionless_audio_uses_prompt_override_on_every_route(tmp_path, monkeypatch, gemini_native):
    from agent.media_input import build_native_media_parts
    monkeypatch.setattr('agent.prompt_builder.AUDIO_ONLY_CAPTION', 'Custom audio caption')
    path = _wav(tmp_path / 'voice.wav')
    missing = str(tmp_path / 'missing.wav')
    parts, skipped = build_native_media_parts('', audio_paths=[missing, str(path)], gemini_native=gemini_native)
    assert [p for p, _ in skipped] == [missing]
    assert parts[0]['text'].startswith(f'Custom audio caption\n\n[Audio attached at: {path}')
    assert parts[1]['type'] == 'input_audio'


def test_gemini_audio_outside_native_limits_falls_back_to_upstream_preparation(tmp_path, monkeypatch):
    from agent import media_input
    clip = tmp_path / 'voice.aiff'
    clip.write_bytes(b'FORMaiff')
    upstream = media_input.PreparedMedia(
        'audio', str(clip), [{'type': 'input_audio', 'input_audio': {'data': 'YWJj', 'format': 'mp3'}}],
        f'[Audio attached at: {clip} | 1.0s]')
    monkeypatch.setattr(media_input, 'prepare_audio', lambda path: upstream)
    parts, skipped = media_input.build_native_media_parts('Hear this', audio_paths=[str(clip)], gemini_native=('audio',))
    assert not skipped
    assert parts[1:] == upstream.parts and upstream.hint in parts[0]['text']
