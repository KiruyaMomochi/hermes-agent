"""Fork Gemini routes extend, rather than replace, upstream media assembly."""
from types import SimpleNamespace

import pytest

from agent import media_input
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run_turn_runner import TurnRunner
from tests.gateway import test_native_audio_input

audio_rig = test_native_audio_input.audio_rig


@pytest.mark.asyncio
async def test_astra_voice_and_video_keep_upstream_preparation(audio_rig, monkeypatch):
    runner, source, audio, stt, _, cfg = audio_rig
    video = audio.with_suffix('.mp4')
    video.write_bytes(b'video')
    cfg['model'] = {'provider': 'openai', 'default': 'gpt-6.3-astra', 'supports_audio': True, 'supports_vision': True}
    monkeypatch.setattr(runner, '_resolve_session_agent_runtime', lambda **_: (
        'gpt-6.3-astra', {'provider': 'openai', 'api_mode': 'codex_responses'}))
    frame = {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,YWJj'}}
    seen = []
    def prepare(path, *, include_audio):
        seen.append((path, include_audio))
        return media_input.PreparedMedia('video', str(path), [frame], '[Video attached]')
    monkeypatch.setattr(media_input, 'prepare_video', prepare)
    event = MessageEvent(text='Listen and watch', source=source, message_type=MessageType.VOICE,
                         media_urls=[str(audio), str(video)], media_types=['audio/wav', 'video/mp4'])
    text = await runner._prepare_inbound_message_text(event=event, source=source, history=[], session_key='astra')
    turn = object.__new__(TurnRunner)
    turn._runner, turn._ctx = runner, SimpleNamespace(session_key='astra', message=text)
    parts = turn._native_image_run_message()
    assert [p['type'] for p in parts] == ['text', 'input_audio', 'image_url']
    assert seen == [(str(video), True)]
    assert parts[1]['input_audio']['format'] == 'wav'
    stt.assert_not_awaited()


@pytest.mark.parametrize('kind', ['audio', 'video'])
def test_explicit_compatibility_and_text_opt_out(kind, monkeypatch):
    # Unknown to the catalog: verdicts come from the route and the slug rule.
    monkeypatch.setattr(media_input, 'lookup_supports_audio', lambda *a, **k: None)
    monkeypatch.setattr('agent.image_routing._lookup_supports_vision', lambda *a, **k: False)
    native, compat = 'https://proxy.example/native', 'https://proxy.example/openai'
    assert kind in media_input.gemini_native_kinds('gemini', 'gemini-4-carbon', native)
    assert media_input.decide_media_input_mode(kind, 'gemini', 'gemini-4-carbon', {}, base_url=native) == 'native'
    # The compatibility path never takes Gemini containers; audio still rides as upstream input_audio.
    assert media_input.gemini_native_kinds('gemini', 'gemini-4-carbon', compat) == ()
    assert media_input.decide_media_input_mode(kind, 'gemini', 'gemini-4-carbon', {}, base_url=compat) == (
        'native' if kind == 'audio' else 'text')
    assert media_input.decide_media_input_mode(kind, 'gemini', 'gemini-4-carbon',
        {'agent': {f'{kind}_input_mode': 'text'}}, base_url=native) == 'text'


def test_explicit_listen_survives_text_admission_mode(monkeypatch):
    from agent.audio_eviction_policy import prepare_audio_for_route
    from agent.tool_audio import prepare_tool_audio_for_api
    cfg = {'agent': {'audio_input_mode': 'text'}}
    monkeypatch.setattr('hermes_cli.config.load_config', lambda: cfg)
    agent = SimpleNamespace(provider='openai', model='gpt-audio', api_mode='chat_completions', base_url='')
    part = {'type': 'input_audio', 'input_audio': {'data': 'YWJj', 'format': 'mp3'}}
    messages = [{'role': 'tool', 'tool_call_id': 'listen-1', 'content': [
        {'type': 'text', 'text': 'Listen to the attached clip'}, part]}]
    prepare_tool_audio_for_api(agent, messages)
    sent = prepare_audio_for_route(agent, messages)
    assert sent[-1]['role'] == 'user'
    assert sent[-1]['content'][-1] == part


def test_astra_catalog_override_survives_fork_replay_filter(monkeypatch):
    from agent.audio_replay import replay_for_agent
    from agent.audio_eviction_policy import prepare_audio_for_route
    cfg = {'model': {'provider': 'openai', 'default': 'gpt-6.3-astra', 'supports_audio': True}}
    monkeypatch.setattr('hermes_cli.config.load_config', lambda: cfg)
    monkeypatch.setattr('hermes_cli.config.load_config_readonly', lambda: cfg)
    agent = SimpleNamespace(provider='openai', model='gpt-6.3-astra', api_mode='codex_responses', base_url='')
    part = {'type': 'input_audio', 'input_audio': {'data': 'YWJj', 'format': 'mp3'}}
    messages = [{'role': 'user', 'content': [{'type': 'text', 'text': 'Listen'}, part]}]
    replay_for_agent(agent, messages)
    assert prepare_audio_for_route(agent, messages)[0]['content'][-1] == part
