"""Native video loading through the real tool registry."""
import asyncio
import json
import pytest

from agent.auxiliary_client import scoped_runtime_main
from tools import vision_tools
from tools.registry import registry


@pytest.mark.parametrize('suffix', ['webm', 'mov', 'mp4', 'm4v', '3gp'])
def test_native_tool_retains_video_without_auxiliary(tmp_path, monkeypatch, suffix):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    path = tmp_path / f'clip.{suffix}'
    path.write_bytes(b'video')
    with scoped_runtime_main({'provider': 'google', 'model': 'gemini-3-pro'}):
        result = registry.dispatch('video_analyze', {'video_url': str(path), 'question': 'What moves?'})
    assert isinstance(result, dict) and result['_multimodal'] is True
    assert result['content'][1]['type'] == 'video_url'
    assert 'What moves?' in result['content'][0]['text']
    assert '[video]' in result['text_summary']
    assert 'base64' not in result['text_summary']
    ref = result['content'][0]['text'].split('[Video attached at: ')[1].split(']')[0]
    from pathlib import Path
    assert Path(ref).read_bytes() == b'video'
    assert Path(ref) != path


def test_unconfigured_fallback_is_local_guidance(tmp_path, monkeypatch):
    monkeypatch.setattr(vision_tools, 'check_video_requirements', lambda: False)
    path = tmp_path / 'clip.mp4'
    path.write_bytes(b'video')
    with scoped_runtime_main({'provider': 'anthropic', 'model': 'claude-sonnet-4-5'}):
        result = registry.dispatch('video_analyze', {'video_url': str(path), 'question': 'What moves?'})
    result = json.loads(result)
    assert result['success'] is True
    assert result['native_video'] is False
    assert str(path) in result['note']
    assert 'ffmpeg' in result['note']


def test_credentialed_claude_without_video_override_stays_local(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'test-anthropic-key')
    (tmp_path / 'config.yaml').write_text('model:\n  provider: anthropic\n  default: claude-sonnet-4-5\n')
    path = tmp_path / 'clip.mp4'
    path.write_bytes(b'video')
    auxiliary = AsyncMock(side_effect=AssertionError('Claude must not receive video_url'))
    monkeypatch.setattr(vision_tools, 'async_call_llm', auxiliary)
    with scoped_runtime_main({'provider': 'anthropic', 'model': 'claude-sonnet-4-5',
                              'api_key': 'test-anthropic-key'}):
        # A real, credentialed image client exists; that is not video capability.
        assert vision_tools.check_video_requirements()
        result = json.loads(registry.dispatch('video_analyze', {'video_url': str(path), 'question': 'Motion?'}))
    assert result['success'] is True
    assert result['native_video'] is False
    assert 'ffmpeg' in result['note']
    auxiliary.assert_not_awaited()


def test_explicit_video_auxiliary_is_preserved(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    (tmp_path / 'config.yaml').write_text(
        'auxiliary:\n  video:\n    model: google/gemini-2.5-flash\n')
    path = tmp_path / 'clip.mp4'
    path.write_bytes(b'video')
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='A rolling ball.'))])
    auxiliary = AsyncMock(return_value=response)
    monkeypatch.setattr(vision_tools, 'async_call_llm', auxiliary)
    with scoped_runtime_main({'provider': 'anthropic', 'model': 'claude-sonnet-4-5'}):
        result = json.loads(registry.dispatch('video_analyze', {'video_url': str(path), 'question': 'Motion?'}))
    assert result['success'] is True
    assert result['analysis'] == 'A rolling ball.'
    assert auxiliary.call_args.kwargs['model'] == 'google/gemini-2.5-flash'
    assert auxiliary.call_args.kwargs['messages'][0]['content'][1]['type'] == 'video_url'


def test_video_default_toolsets():
    from tools.toolsets import resolve_toolset
    from hermes_cli.config import load_config
    from hermes_cli.tools_config import _get_platform_tools
    for bundle in ('hermes-cli', 'hermes-gateway', 'hermes-telegram', 'safe'):
        assert 'video_analyze' in resolve_toolset(bundle)
    for platform in ('cli', 'telegram', 'discord'):
        names = set().union(*(set(resolve_toolset(toolset)) for toolset in _get_platform_tools(load_config(), platform)))
        assert 'video_analyze' in names


def test_auxiliary_route_does_not_encode_oversized_video(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock
    from agent.video_routing import MAX_VIDEO_BYTES
    path = tmp_path / 'large.mp4'
    with path.open('wb') as stream:
        stream.truncate(MAX_VIDEO_BYTES + 1)
    auxiliary = AsyncMock(side_effect=AssertionError('oversized video sent to auxiliary'))
    monkeypatch.setattr(vision_tools, 'async_call_llm', auxiliary)
    result = json.loads(asyncio.run(vision_tools.video_analyze_tool(str(path), 'Describe')))
    assert result['success'] is True
    assert str(path) in result['analysis']
    assert 'ffmpeg' in result['analysis']
    auxiliary.assert_not_awaited()


def test_url_video_preserves_container_and_retained_bytes(tmp_path, monkeypatch, public_dns):
    import base64
    import httpx
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=b'webm video'))
    monkeypatch.setattr('utils.url_safety.create_ssrf_safe_async_client',
                        lambda **kwargs: httpx.AsyncClient(transport=transport, **kwargs))
    with scoped_runtime_main({'provider': 'gemini', 'model': 'gemini-4-argon'}):
        result = registry.dispatch('video_analyze', {'video_url': 'https://media.example.test/clip.webm?download=1', 'question': 'Motion?'})
    assert result['_multimodal'] is True
    assert result['content'][1]['video_url']['url'] == 'data:video/webm;base64,' + base64.b64encode(b'webm video').decode()
