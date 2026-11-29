"""Inbound video uses the executing session's model and preserves fallback notes."""
from types import SimpleNamespace

import pytest

from gateway.platforms.event import MessageEvent, MessageType
from gateway.run_turn_runner import TurnRunner
from tests.gateway import test_native_audio_input

audio_rig = test_native_audio_input.audio_rig


@pytest.mark.asyncio
@pytest.mark.parametrize('native', [True, False])
async def test_inbound_video_routes_at_execution(audio_rig, native, monkeypatch):
    runner, source, audio, _, _, _ = audio_rig
    monkeypatch.setattr(runner, '_resolve_session_agent_runtime', lambda **_: (
        ('gemini-3-pro', {'provider': 'google'}) if native else ('claude-sonnet-4-5', {'provider': 'anthropic'})))
    path = audio.with_suffix('.mp4')
    path.write_bytes(b'video')
    event = MessageEvent(text='Describe motion', source=source, message_type=MessageType.VIDEO,
                         media_urls=[str(path)], media_types=['video/mp4'])
    text = await runner._prepare_inbound_message_text(event=event, source=source, history=[], session_key='video')
    turn = object.__new__(TurnRunner)
    turn._runner = runner
    turn._ctx = SimpleNamespace(session_key='video', message=text)

    parts = turn._native_image_run_message()
    assert str(path) in str(parts)
    assert ('data:video/' in str(parts)) is native
    if native:
        assert 'not inlined' not in str(parts)
    assert turn._native_image_run_message() == text


@pytest.mark.asyncio
async def test_refused_video_does_not_leak_into_next_text_turn(audio_rig, monkeypatch):
    from unittest.mock import AsyncMock
    runner, source, audio, _, _, _ = audio_rig
    path = audio.with_suffix('.mp4')
    path.write_bytes(b'video')
    event = MessageEvent(text='Refused', source=source, message_type=MessageType.VIDEO,
                         media_urls=[str(path)], media_types=['video/mp4'])
    references = AsyncMock(side_effect=[None, ('Unrelated text', '')])
    monkeypatch.setattr('gateway.session_context_refs.authored_reference_context', references)
    assert await runner._prepare_inbound_message_text(
        event=event, source=source, history=[], session_key='video') is None
    plain = MessageEvent(text='Unrelated text', source=source)
    text = await runner._prepare_inbound_message_text(
        event=plain, source=source, history=[], session_key='video')
    turn = object.__new__(TurnRunner)
    turn._runner, turn._ctx = runner, SimpleNamespace(session_key='video', message=text)

    assert turn._native_image_run_message() == 'Unrelated text'


@pytest.mark.asyncio
async def test_video_admission_retention_survives_staging_delete(audio_rig, tmp_path, monkeypatch):
    from gateway.session_envelope import snapshot_native, restore_native
    from gateway.session_ingress_media import release_admission_media
    from tests.gateway.fixtures.storage_handles import storage_handle
    from tests.fixtures.storage_seed import seed_messages, seed_session
    from tests.fixtures.storage_read import conversation
    from tests.agent.test_video_replay import _agent
    from tests.agent.test_audio_tool_replay import _wire
    from pathlib import Path
    runner, source, audio, _, _, _ = audio_rig
    adapter = SimpleNamespace()
    monkeypatch.setattr(runner, '_adapter_for_source', lambda _: adapter)
    path = audio.with_suffix('.mp4')
    path.write_bytes(b'video')
    event = MessageEvent(text='Watch motion', source=source, message_id='video-1', message_type=MessageType.VIDEO,
                         media_urls=[str(path)], media_types=['video/mp4'])
    payload = snapshot_native(runner, event)
    db = storage_handle(tmp_path / 'home')
    try:
        seed_session(db, 'native-video', 'telegram')
        epoch = db.runtime.begin_epoch(instance_id='video-test')
        row, _ = db.admissions.admit(epoch=epoch, principal_id='user:42', session_id='native-video',
                                    request_id='video-1', payload=payload)
        path.unlink()
        restored = restore_native(db.admissions.get(admission_id=row.admission_id).payload, runner)
        retained = Path(restored.media_urls[0])
        key = runner._session_key_for_source(restored.source)
        text = await runner._prepare_inbound_message_text(event=restored, source=restored.source, history=[], session_key=key)
        turn = object.__new__(TurnRunner)
        turn._runner, turn._ctx = runner, SimpleNamespace(session_key=key, message=text)
        parts = turn._native_image_run_message()
        seed_messages(db, 'native-video', {'role': 'user', 'content': parts})
        rows = conversation(db, 'native-video')
        assert '[video]' in rows[0]['content'] and 'base64' not in rows[0]['content']
        agent = _agent()
        agent.persistence, agent.session_id = db, 'native-video'
        assert _wire(agent, rows)[0]['content'] == parts
        claim = db.admissions.claim(epoch=epoch, session_id='native-video')
        db.admissions.settle(epoch=epoch, admission_id=row.admission_id, generation=claim.generation, outcome='completed')
        release_admission_media(db, row.admission_id)
        assert retained.exists()
        # Admission cleanup is wall-clock bounded, independently of human-turn replay.
        # A swept clip must degrade to its durable marker without failing the turn.
        import os
        import time
        from gateway.session_ingress_media import sweep_settled_media
        os.utime(retained, (0, 0))
        assert sweep_settled_media(db, now=time.time() + 3601) == 1
        assert not retained.exists()
        wire = _wire(agent, rows)
        assert '[video]' in str(wire) and 'base64' not in str(wire)
    finally:
        db.close()


@pytest.mark.asyncio
async def test_mixed_image_audio_video_wire_prefix_survives_reload(audio_rig, tmp_path, monkeypatch):
    from PIL import Image
    from gateway.session_ingress_media import capture_native_media
    from tests.fixtures.storage_read import conversation
    from tests.agent.test_video_replay import _agent
    from tests.agent.test_audio_tool_replay import _wire
    runner, source, audio, stt, _, _ = audio_rig
    monkeypatch.setattr(runner, '_decide_image_input_mode', lambda **kwargs: 'native')
    image = tmp_path / 'scene.png'
    Image.new('RGB', (2, 2)).save(image)
    video = tmp_path / 'scene.mp4'
    video.write_bytes(b'video')
    refs = [item['path'] for item in capture_native_media([image, audio, video])]
    (tmp_path / 'home' / 'config.yaml').write_text('agent:\n  image_input_mode: native\n')
    event = MessageEvent(text='Compare all media', source=source, message_type=MessageType.PHOTO,
                         media_urls=refs, media_types=['image/png', 'audio/wav', 'video/mp4'])
    text = await runner._prepare_inbound_message_text(event=event, source=source, history=[], session_key='mixed')
    turn = object.__new__(TurnRunner)
    turn._runner, turn._ctx = runner, SimpleNamespace(session_key='mixed', message=text)
    parts = turn._native_image_run_message()
    assert [part['type'] for part in parts] == ['text', 'image_url', 'input_audio', 'video_url']
    assert turn._native_image_run_message() == text  # one shared buffer, consumed once
    stt.assert_not_awaited()
    original = [{'role': 'user', 'content': parts}]
    from tests.gateway.fixtures.storage_handles import storage_handle
    from tests.fixtures.storage_seed import seed_messages, seed_session
    db = storage_handle(tmp_path / 'home')
    seed_session(db, 'mixed', 'telegram')
    seed_messages(db, 'mixed', *original)
    restored = conversation(db, 'mixed')
    assert isinstance(restored[0]['content'], list)
    db.admissions.admit(epoch=db.runtime.begin_epoch(instance_id='mixed'), principal_id='p', session_id='mixed',
                        request_id='mixed', payload={'text': 'Compare', 'attachments_v1': {
                            'media': capture_native_media([image, audio, video])}})
    agent = _agent()
    agent.persistence, agent.session_id = db, 'mixed'
    assert _wire(agent, restored)[0]['content'] == _wire(_agent(), original)[0]['content']
    from agent.image_replay import recover_replay_too_large
    wire = _wire(agent, restored)
    assert recover_replay_too_large(agent, 413, wire)
    assert 'video_url' not in str(_wire(agent, restored)) and 'input_audio' not in str(_wire(agent, restored))
    agent.base_url = 'https://other.example.test/v1beta'
    assert _wire(agent, restored)[0]['content'] == _wire(_agent(), original)[0]['content']


@pytest.mark.asyncio
async def test_gemini_slug_without_native_video_keeps_frames_through_send(audio_rig, monkeypatch):
    """Receipt and replay share ``supports_native_video``: a Gemini slug outside it gets upstream frames,
    never a container that video replay would strip before send."""
    from agent import media_input
    from agent.video_replay import replay_for_agent
    runner, source, audio, _, _, _ = audio_rig
    monkeypatch.setattr(runner, '_resolve_session_agent_runtime', lambda **_: ('gemini-2.0-flash', {'provider': 'gemini'}))
    monkeypatch.setattr('agent.image_routing._lookup_supports_vision', lambda *a, **k: True)
    frame = {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,YWJj'}}
    monkeypatch.setattr(media_input, 'prepare_video', lambda path, *, include_audio: media_input.PreparedMedia(
        'video', str(path), [frame], f'[Video attached at: {path} | 1.0s]'))
    path = audio.with_suffix('.mp4')
    path.write_bytes(b'video')
    event = MessageEvent(text='Describe motion', source=source, message_type=MessageType.VIDEO,
                         media_urls=[str(path)], media_types=['video/mp4'])
    text = await runner._prepare_inbound_message_text(event=event, source=source, history=[], session_key='flash')
    turn = object.__new__(TurnRunner)
    turn._runner, turn._ctx = runner, SimpleNamespace(session_key='flash', message=text)
    messages = [{'role': 'user', 'content': turn._native_image_run_message()}]
    replay_for_agent(SimpleNamespace(provider='gemini', model='gemini-2.0-flash', base_url=''), messages)
    assert frame in messages[0]['content']
    assert 'video_url' not in str(messages)
