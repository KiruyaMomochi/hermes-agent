"""Video replay ages by user turns, not by the arrival of another video."""
import copy

import pytest

from tests.agent.test_audio_tool_replay import _wire


def _rows(tmp_path):
    from agent.video_routing import build_video_parts
    from gateway.session_ingress_media import capture_native_media
    path = tmp_path / 'clip.mp4'
    path.write_bytes(b'video-payload')
    ref = capture_native_media([path])[0]['path']
    return [{'role': 'user', 'content': build_video_parts('Watch', [ref], native=True)}]


def _agent():
    from tests.agent.test_audio_tool_replay import _agent
    agent = _agent()
    agent.base_url = 'https://ai.example.test/genai/v1beta'
    return agent


def test_replay_exact_prefix_then_ages_after_five_followups(tmp_path):
    from session_rules.turns import durable_content
    rows = _rows(tmp_path)
    original = copy.deepcopy(rows)
    prefix = _wire(_agent(), rows)[0]['content']
    stored = durable_content(rows[0]['content'])
    assert '[video]' in stored
    assert 'base64' not in stored
    restored = [{'role': 'user', 'content': stored}]
    from tests.agent.test_audio_replay import _admit
    from tests.gateway.fixtures.storage_handles import storage_handle
    from tests.fixtures.storage_seed import seed_session
    db = storage_handle(tmp_path)
    seed_session(db, 'audio-session', 'desktop')
    agent = _agent()
    assert 'base64' not in str(_wire(agent, restored))
    _admit(agent, db, tmp_path / 'clip.mp4')
    assert _wire(agent, restored)[0]['content'] == prefix
    for turn in range(1, 8):
        restored.extend([{'role': 'assistant', 'content': 'Answer'}, {'role': 'user', 'content': f'Followup {turn}'}])
        wire = _wire(agent, restored)
        assert (wire[0]['content'] == prefix) is (turn <= 5)
    assert rows == original


@pytest.mark.parametrize('provider,model', [('anthropic', 'claude-sonnet-4-5'), ('openai-codex', 'gpt-5-codex'),
                                          ('openrouter', 'google/gemini-3-pro')])
def test_model_switch_strips_live_and_persisted_video(tmp_path, provider, model):
    from session_rules.turns import durable_content
    rows = _rows(tmp_path)
    for content in (rows[0]['content'], durable_content(rows[0]['content'])):
        agent = _agent()
        agent.provider, agent.model = provider, model
        wire = _wire(agent, [{'role': 'user', 'content': content}])
        assert 'base64' not in str(wire)
        assert '[video]' in str(wire)


def test_only_one_video_and_zero_disables_followup_replay(tmp_path, monkeypatch):
    rows = _rows(tmp_path)
    rows.extend([{'role': 'assistant', 'content': 'OK'}, *_rows(tmp_path)])
    wire = _wire(_agent(), rows)
    assert str(wire).count('data:video/') == 1
    monkeypatch.setattr('hermes_cli.config.load_config_readonly', lambda: {'video': {'replay_user_turns': 0}})
    rows.extend([{'role': 'assistant', 'content': 'OK'}, {'role': 'user', 'content': 'More?'}])
    assert 'base64' not in str(_wire(_agent(), rows))


def test_desktop_file_reference_is_retained_and_loaded_on_wire(tmp_path):
    from agent.context_references import preprocess_context_references
    path = tmp_path / 'upload.mp4'
    path.write_bytes(b'\x00\x00\x00\x18ftypmp42-video')
    ctx = preprocess_context_references('Watch @file:upload.mp4', cwd=tmp_path, context_length=100000)
    assert not ctx.blocked
    from tui_gateway.server import _route_turn_images
    assert len(ctx.video_paths) == 1
    path.unlink()
    parts = _route_turn_images(_agent(), ctx.message, ctx.video_paths)
    assert 'data:video/' in str(_wire(_agent(), [{'role': 'user', 'content': parts}]))


def test_video_estimate_is_not_base64_text():
    from agent.model_metadata import estimate_messages_tokens_rough, estimate_request_tokens_rough
    def estimate(data):
        rows = [{'role': 'user', 'content': [
            {'type': 'video_url', 'video_url': {'url': 'data:video/mp4;base64,' + data}},
        ]}]
        return estimate_messages_tokens_rough(rows), estimate_request_tokens_rough(rows)
    assert estimate('A' * 1000000) == estimate('AAAA')
    assert estimate('AAAA')[0] >= 4096


def test_two_videos_in_one_turn_keep_only_newest(tmp_path):
    from agent.video_routing import build_video_parts
    from gateway.session_ingress_media import capture_native_media
    paths = []
    for index in range(2):
        path = tmp_path / f'{index}.mp4'
        path.write_bytes(f'video-{index}'.encode())
        paths.append(capture_native_media([path])[0]['path'])
    rows = [{'role': 'user', 'content': build_video_parts('Compare', paths, native=True)}]
    assert str(_wire(_agent(), rows)).count('data:video/') == 1


def test_tool_round_does_not_count_as_human_followup(tmp_path, monkeypatch):
    from tests.agent.test_audio_tool_replay import _listen
    video = _rows(tmp_path)[0]['content']
    audio, _ = _listen(tmp_path)
    monkeypatch.setattr('hermes_cli.config.load_config_readonly', lambda: {'video': {'replay_user_turns': 0}})
    agent = _agent()
    rows = [{'role': 'user', 'content': 'Load both'},
            {'role': 'assistant', 'content': '', 'tool_calls': [
                {'id': name, 'type': 'function', 'function': {'name': name, 'arguments': '{}'}}
                for name in ('video_analyze', 'clip.wav')]},
            {'role': 'tool', 'tool_call_id': 'video_analyze', 'content': video}, audio]
    assert 'data:video/' in str(_wire(agent, rows))


@pytest.mark.parametrize('invalid', ['changed', 'foreign', 'missing', 'outside', 'symlink'])
def test_replay_retention_fences(tmp_path, monkeypatch, invalid):
    from pathlib import Path
    from session_rules.turns import durable_content
    rows = _rows(tmp_path)
    stored = durable_content(rows[0]['content'])
    ref = stored.split('[Video attached at: ')[1].split(']')[0]
    path = Path(ref)
    actions = {
        'changed': lambda: path.write_bytes(b'changed'),
        'foreign': lambda: monkeypatch.setenv('HERMES_HOME', str(tmp_path / 'other')),
        'missing': path.unlink,
        'symlink': lambda: (path.unlink(), path.symlink_to(tmp_path / 'clip.mp4')),
    }
    if invalid in actions:
        actions[invalid]()
    if invalid == 'outside':
        stored = stored.replace(ref, str(tmp_path / 'clip.mp4'))
    rows = [{'role': 'user', 'content': stored}]
    agent = _agent()
    agent._clip_replay = {'attached': frozenset([ref, str(tmp_path / 'clip.mp4')])}
    assert 'base64' not in str(_wire(agent, rows))


def test_video_config_loader_and_turn_freeze(tmp_path, monkeypatch):
    from hermes_yaml import safe_dump
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    config = tmp_path / 'config.yaml'
    config.write_text(safe_dump({'video': {'replay_user_turns': 1}}))
    rows = _rows(tmp_path)
    rows.extend([{'role': 'assistant', 'content': 'OK'}, {'role': 'user', 'content': 'More?'}])
    agent = _agent()
    assert 'base64' in str(_wire(agent, rows))
    config.write_text(safe_dump({'video': {'replay_user_turns': 0}}))
    assert 'base64' in str(_wire(agent, rows))
    agent._current_turn_timestamp += 1
    assert 'base64' not in str(_wire(agent, rows))


def test_sqlite_tool_roundtrip_keeps_identical_prefix(tmp_path):
    from agent.auxiliary_client import scoped_runtime_main
    from session_rules.turns import durable_content
    from tests.fixtures.storage_read import conversation
    from tests.fixtures.storage_seed import seed_messages, seed_session
    from tests.gateway.fixtures.storage_handles import storage_handle
    from tools import vision_tools
    from tools.registry import registry
    path = tmp_path / 'clip.mp4'
    path.write_bytes(b'video')
    with scoped_runtime_main({'provider': 'google', 'model': 'gemini-3-pro'}):
        result = registry.dispatch('video_analyze', {'video_url': str(path), 'question': 'Motion?'})
    rows = [{'role': 'user', 'content': 'Watch'},
            {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'video', 'type': 'function', 'function': {'name': 'video_analyze', 'arguments': '{}'}}]},
            {'role': 'tool', 'tool_call_id': 'video', 'content': result}]
    db = storage_handle(tmp_path)
    seed_session(db, 'video', 'desktop')
    for row in rows:
        seed_messages(db, 'video', {**row, 'content': durable_content(row.get('content')), 'timestamp': 1000})
    path.unlink()
    restored = conversation(db, 'video')
    fields = {'role', 'content', 'tool_call_id', 'tool_calls'}
    wire = lambda messages: [{k: v for k, v in row.items() if k in fields} for row in _wire(_agent(), messages)]
    assert wire(restored) == wire(rows)
    assert 'base64' not in str(restored)
