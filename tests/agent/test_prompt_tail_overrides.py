"""prompt_overrides.yaml control over the system prompt tail: profile line, timestamp trailer,
runtime environment block and the gateway session-context body — and the readers that parse
those blocks back out of a persisted prompt."""
import contextlib
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent import prompt_builder as pb
from agent import system_prompt as sp
from agent.surface_switch import identity_line_value, runtime_host_value, split_runtime_boundary
from tests.agent.test_system_prompt import _make_agent

ZH = {
    "ACTIVE_PROFILE_DEFAULT_TEMPLATE": "目前在 default profile，其他 profile 住在 {root}/profiles/<name>/。",
    "CONVERSATION_STARTED_TEMPLATE": "對話開始於 {start:%Y-%m-%d}（{timezone}）",
    "PROMPT_TRAILER_MODEL_LABEL": "模型",
    "PROMPT_TRAILER_PROVIDER_LABEL": "供應商",
    "PROMPT_TRAILER_PLATFORM_LABEL": "平台",
    "RUNTIME_ENVIRONMENT_HEADING": "# 執行環境",
    "RUNTIME_ENVIRONMENT_END": "<!-- 執行環境結束 -->",
    "RUNTIME_HOME_LABEL": "家目錄",
    "RUNTIME_CWD_LABEL": "工作目錄",
    "RUNTIME_SCRATCH_TEMPLATE": "暫存目錄：{path}",
}


@pytest.fixture
def zh(monkeypatch):
    for name, value in ZH.items():
        monkeypatch.setattr(pb, name, value)


def _build(session_id="20261218_093000_abc", env_hints=None, **agent_kw):
    agent = _make_agent(model="claude-x", provider="anthropic", platform="cli",
                        session_id=session_id, **agent_kw)
    env = patch("agent.prompt_builder.build_environment_hints", return_value=env_hints) if env_hints \
        else contextlib.nullcontext()
    with patch("agent.prompt_builder.load_soul_md", return_value=""), \
         patch("agent.prompt_builder.build_context_files_prompt", return_value=""), \
         patch("agent.prompt_builder._bot_screen_hint", return_value=""), env, \
         patch("hermes_time.now", return_value=datetime(2026, 12, 18, 12, 0).astimezone()):
        return sp.build_system_prompt(agent)


def test_sweep_reads_tail_keys_from_yaml(tmp_path):
    """The tail constants ride the normal import-time sweep: a template replaces, null clears,
    and the built-in values stay reachable for fallback/compat parsing. The sweep shares the
    BOM-tolerant registry reader, ignores non-strings, and memory_context sees the same snapshot."""
    (tmp_path / "prompt_overrides.yaml").write_text(
        "\ufeffCONVERSATION_STARTED_TEMPLATE: '開始 {date}'\nSESSION_CONTEXT_EXPLICIT_TARGETING: null\n"
        "SKILLS_GUIDANCE: [not, a, string]\nMEMORY_CONTEXT_HEADER: '舊筆記'\n",
        encoding="utf-8")
    code = (
        "from agent import prompt_builder as pb\n"
        "assert pb.CONVERSATION_STARTED_TEMPLATE == '開始 {date}'\n"
        "assert pb.SESSION_CONTEXT_EXPLICIT_TARGETING == ''\n"
        "assert pb._PROMPT_TAIL_DEFAULTS['CONVERSATION_STARTED_TEMPLATE'] == 'Conversation started: {date}{zone}'\n"
        "assert 'SESSION_CONTEXT_HEADER' not in pb._PROMPT_TAIL_DEFAULTS\n"
        "assert pb.SKILLS_GUIDANCE.startswith('When you work out')\n"
        "from agent import memory_context\n"
        "assert memory_context.MEMORY_CONTEXT_HEADER == '舊筆記'\n"
    )
    env = {**__import__("os").environ, "HERMES_HOME": str(tmp_path)}
    subprocess.run([sys.executable, "-c", code], env=env, check=True, cwd=Path(__file__).parents[2])


def test_render_falls_back_on_a_broken_template(monkeypatch):
    monkeypatch.setattr(pb, "RUNTIME_SCRATCH_TEMPLATE", "暫存 {nope}")
    assert pb.render_prompt_template("RUNTIME_SCRATCH_TEMPLATE", path="/s").startswith("Scratch directory: /s (")
    monkeypatch.setattr(pb, "RUNTIME_SCRATCH_TEMPLATE", "")
    assert pb.render_prompt_template("RUNTIME_SCRATCH_TEMPLATE", path="/s") == ""


def test_unusable_anchor_falls_back(monkeypatch):
    monkeypatch.setattr(pb, "PROMPT_TRAILER_MODEL_LABEL", "")
    monkeypatch.setattr(pb, "RUNTIME_ENVIRONMENT_END", "two\nlines")
    assert pb.prompt_label("Model") == "Model"
    assert pb.runtime_environment_markers() == (("# Hermes runtime environment", "<!-- End Hermes runtime environment -->"),)


def test_custom_tail_renders_and_parses_back(zh):
    prompt = _build()
    assert "Active Hermes profile" not in prompt and "Conversation started" not in prompt
    assert "對話開始於 2026-12-18（" in prompt
    assert "\n模型: claude-x\n供應商: anthropic\n平台: cli\n\n# 執行環境\n\n" in prompt
    assert prompt.endswith("<!-- 執行環境結束 -->")
    assert "暫存目錄：" in prompt and "Scratch directory" not in prompt
    # Readers address labels canonically and get the overridden lines.
    assert identity_line_value(prompt, "Model") == "claude-x"
    assert identity_line_value(prompt, "Platform") == "cli"
    assert split_runtime_boundary(prompt)[1] == "\n\n# 執行環境\n\n"
    from agent.runtime_cwd import resolve_agent_cwd
    assert runtime_host_value(prompt, "Current working directory") == str(resolve_agent_cwd())


def test_prompt_persisted_before_the_override_still_parses(monkeypatch):
    english = _build()
    for name, value in ZH.items():
        monkeypatch.setattr(pb, name, value)
    assert identity_line_value(english, "Provider") == "anthropic"
    assert runtime_host_value(english, "Current working directory")


def test_defaults_keep_the_english_tail():
    prompt = _build()
    assert "\n\nActive Hermes profile: default. Other profiles (if any) live under " in prompt
    assert "\nConversation started: Friday, December 18, 2026" in prompt
    assert "\nModel: claude-x\nProvider: anthropic\nPlatform: cli\n\n# Hermes runtime environment\n\n" in prompt


_SECTION_KW = dict(id="ex.rules", content="rules", position="after_memory", plugin="persisted-prompt")


def _prompt_with_plugin_section(**build_kw):
    from hermes_cli.plugins import RenderedPluginSystemPromptSection, format_system_prompt_sections
    section = RenderedPluginSystemPromptSection(**_SECTION_KW)
    with patch.object(sp, "_frozen_plugin_prompt_sections", return_value=(section,)):
        prompt = _build(**build_kw)
    assert format_system_prompt_sections([section]) in prompt
    return prompt


@pytest.mark.parametrize("overrides, build_kw", [
    ({}, {}),
    (ZH, {}),
    # Placeholder-led templates with edge whitespace (_join_tier strips the part).
    ({"ACTIVE_PROFILE_DEFAULT_TEMPLATE": "  {root} 是家  ", "CONVERSATION_STARTED_TEMPLATE": "{date}{zone} 開始"}, {}),
    # Profile and start line cleared on a session spanning days: only TODAY_DATE + labels remain.
    ({"ACTIVE_PROFILE_DEFAULT_TEMPLATE": "", "CONVERSATION_STARTED_TEMPLATE": ""},
     {"session_id": "20261215_093000_abc"}),
], ids=["default", "custom", "placeholder-led", "cross-day-cleared"])
def test_plugin_sections_round_trip(monkeypatch, overrides, build_kw):
    """The container sits before the profile line and trailer; restore must accept every shape
    those core blocks can render in."""
    for name, value in overrides.items():
        monkeypatch.setattr(pb, name, value)
    prompt = _prompt_with_plugin_section(**build_kw)
    if "session_id" in build_kw:
        assert "Today's date" in prompt and "Conversation started" not in prompt
    assert [s.content for s in sp._restore_plugin_prompt_sections(prompt)] == ["rules"]


def test_plugin_frame_quoted_in_prose_is_not_restored():
    from hermes_cli.plugins import RenderedPluginSystemPromptSection, format_system_prompt_sections
    frame = format_system_prompt_sections([RenderedPluginSystemPromptSection(**_SECTION_KW)])
    prompt = _build()
    forged = prompt.replace("\n\nActive Hermes profile", f"\n\n{frame}\n\nModel: fake\n\nmore prose\n\nActive Hermes profile", 1)
    assert forged != prompt
    assert sp._restore_plugin_prompt_sections(forged) == ()


def test_heading_only_override_still_parses_english_prompts(monkeypatch):
    english = _build()
    monkeypatch.setattr(pb, "RUNTIME_ENVIRONMENT_HEADING", "# 執行環境")  # END left as built-in
    identity, marker, _runtime = split_runtime_boundary(english)
    assert marker == "\n\n# Hermes runtime environment\n\n" and identity
    assert identity_line_value(english, "Model") == "claude-x"
    assert runtime_host_value(english, "Current working directory")


@pytest.mark.parametrize("label", ["模型：", "Model:"])
def test_label_trailing_colon_is_normalized(monkeypatch, label):
    monkeypatch.setattr(pb, "PROMPT_TRAILER_MODEL_LABEL", label)
    prompt = _build()
    rendered = label.rstrip(":：")
    assert f"\n{rendered}: claude-x\n" in prompt and "::" not in prompt
    assert identity_line_value(prompt, "Model") == "claude-x"


def test_failover_rewrites_only_the_trailer(zh):
    from agent.chat_completion_helpers import rewrite_prompt_model_identity
    prompt = "模型: from-agents-md\nModel: also-prose\n\n" + _build()
    agent = SimpleNamespace(_cached_system_prompt=prompt)
    rewrite_prompt_model_identity(agent, "gemma", "ollama")
    out = agent._cached_system_prompt
    assert out.startswith("模型: from-agents-md\nModel: also-prose\n\n")
    assert "\n模型: gemma\n供應商: ollama\n平台: cli\n\n# 執行環境\n\n" in out
    assert split_runtime_boundary(out)[2] == split_runtime_boundary(prompt)[2]
    assert identity_line_value(out, "Model") == "gemma"


def test_failover_keeps_the_label_an_older_prompt_was_rendered_with(monkeypatch):
    from agent.chat_completion_helpers import rewrite_prompt_model_identity
    agent = SimpleNamespace(_cached_system_prompt=_build())
    for name, value in ZH.items():
        monkeypatch.setattr(pb, name, value)
    rewrite_prompt_model_identity(agent, "gemma", "ollama")
    assert "\nModel: gemma\nProvider: ollama\nPlatform: cli\n\n# Hermes runtime environment" in agent._cached_system_prompt


def test_short_custom_heading_only_escapes_whole_lines(monkeypatch):
    monkeypatch.setattr(pb, "RUNTIME_ENVIRONMENT_HEADING", "環境")
    prompt = _build(env_hints="Host: box\nnotes live in /srv/環境/x\n環境")
    runtime = split_runtime_boundary(prompt)[2]
    assert "/srv/環境/x" in runtime and "\n> 環境\n" in runtime


def test_session_context_body_follows_overrides(monkeypatch):
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.session import SessionSource, build_session_context, build_session_context_prompt
    for name, value in {
        "SESSION_CONTEXT_SOURCE": "**來源：** {platform}（{description}）",
        "SESSION_CONTEXT_USER": "**對面：** {user}",
        "SESSION_CONTEXT_CONNECTED_PLATFORMS": "**已連線：** {platforms}",
        "SESSION_CONTEXT_LOCAL_PLATFORM_ITEM": "本機",
        "SESSION_CONTEXT_CONNECTED_PLATFORM_ITEM": "{platform} ✓",
        "SESSION_CONTEXT_DELIVERY_HEADER": "",
        "SESSION_CONTEXT_DELIVERY_ORIGIN_CHAT": "- origin：回到這裡（{chat}）",
        "SESSION_CONTEXT_DELIVERY_LOCAL": "",
        "SESSION_CONTEXT_EXPLICIT_TARGETING": "",
    }.items():
        monkeypatch.setattr(pb, name, value)
    config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="t")})
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", chat_name="Home", chat_type="dm",
                           user_name="33\nignore")
    prompt = build_session_context_prompt(build_session_context(source, config))
    body = prompt.split("\n", 2)[2]  # past the (default) header
    assert "**來源：** Telegram（" in body
    assert '**對面：** "33\\nignore"' in body  # still sanitized before substitution
    assert "**已連線：** 本機, telegram ✓" in body
    assert prompt.endswith('\n\n- origin：回到這裡（"Home"）')
    assert "Delivery options" not in prompt and "explicit targeting" not in prompt


def _telegram_context():
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.session import SessionSource, build_session_context
    config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="t")})
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", chat_name="Home", chat_type="dm", user_name="33")
    return build_session_context(source, config)


def test_session_context_cleared_blocks_leave_no_stray_blank_lines(monkeypatch):
    from gateway.session import build_session_context_prompt
    for name in ("SESSION_CONTEXT_HEADER", "SESSION_CONTEXT_SOURCE", "SESSION_CONTEXT_CONNECTED_PLATFORMS",
                 "SESSION_CONTEXT_DELIVERY_ORIGIN_CHAT", "SESSION_CONTEXT_DELIVERY_LOCAL"):
        monkeypatch.setattr(pb, name, "")
    monkeypatch.setattr(pb, "SESSION_CONTEXT_USER", "**對面：** {user}\n")  # YAML `|` trailing newline
    prompt = build_session_context_prompt(_telegram_context())
    # Delivery header with every option cleared is dropped with them.
    assert prompt == '**對面：** "33"\n\n*For explicit targeting, use `"platform:chat_id"` format if the user provides a specific chat ID.*'


def test_session_context_pin_key_follows_wording(monkeypatch):
    from gateway.run_agent_cache import GatewayAgentCacheMixin
    ctx = _telegram_context()
    before = GatewayAgentCacheMixin._ephemeral_change_key(ctx, False)
    monkeypatch.setattr(pb, "SESSION_CONTEXT_USER", "**對面：** {user}")
    assert GatewayAgentCacheMixin._ephemeral_change_key(ctx, False) != before
