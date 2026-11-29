"""Bounded native video inputs and provider-safe routing."""
import base64

import pytest


def test_native_video_bytes_and_fallback(tmp_path):
    from agent.video_routing import build_video_parts, supports_native_video

    path = tmp_path / 'clip.mov'
    path.write_bytes(b'video bytes')
    assert supports_native_video('google', 'gemini-4-argon')
    assert supports_native_video('gemini', 'google/gemini-2.5-flash')
    for provider in ('custom', 'openrouter', 'openai'):
        assert not supports_native_video(provider, 'google/gemini-2.5-flash')
    assert not supports_native_video('openai-codex', 'gemini-3-pro')
    assert not supports_native_video('anthropic', 'claude-sonnet-4-5')
    assert not supports_native_video('custom', 'gemini-2.5garbage')
    parts = build_video_parts('Describe', [str(path)], native=True)
    assert parts[0]['text'].startswith('Describe')
    assert parts[1] == {'type': 'video_url', 'video_url': {'url':
        'data:video/mov;base64,' + base64.b64encode(b'video bytes').decode()}}
    fallback = build_video_parts('Describe', [str(path)], native=False)
    assert len(fallback) == 1
    assert str(path) in fallback[0]['text']


@pytest.mark.parametrize('kind', ['empty', 'large', 'missing', 'secret'])
def test_unloadable_video_keeps_path_note(tmp_path, monkeypatch, kind):
    from agent.video_routing import MAX_VIDEO_BYTES, build_video_parts

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    path = tmp_path / 'clip.mp4'
    if kind == 'empty':
        path.touch()
    elif kind == 'large':
        with path.open('wb') as stream:
            stream.truncate(MAX_VIDEO_BYTES + 1)
    elif kind == 'secret':
        secret = tmp_path / 'auth.json'
        secret.write_text('secret')
        path.symlink_to(secret)
    parts = build_video_parts('Describe', [str(path)], native=True)
    assert len(parts) == 1
    assert str(path) in parts[0]['text']
    assert 'not inlined' in parts[0]['text']
