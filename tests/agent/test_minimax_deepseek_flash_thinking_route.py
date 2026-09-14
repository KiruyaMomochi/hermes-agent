"""MiniMax serves DeepSeek-Flash with signed thinking blocks that replay intact across turns."""

from types import SimpleNamespace

import pytest

from agent.anthropic_message_convert import convert_messages_to_anthropic
from agent.anthropic_thinking_policy import native_anthropic_preserves_prior_thinking
from agent.anthropic_thinking_replay import tracks_rejected_thinking

MINIMAX_URLS = ("https://api.minimaxi.com/anthropic", "https://api.minimax.io/anthropic")


@pytest.mark.parametrize("url", MINIMAX_URLS)
@pytest.mark.parametrize("model", ["DeepSeek-Flash", "deepseek-flash", "MiniMax-M4", "MiniMax-M3"])
def test_minimax_endpoint_replays_signed_thinking_for_every_model_it_serves(url, model):
    assert native_anthropic_preserves_prior_thinking(url, model)
    assert tracks_rejected_thinking(SimpleNamespace(api_mode="anthropic_messages", base_url=url, model=model))
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "hello",
            "reasoning_details": [{"type": "thinking", "thinking": "prior step", "signature": "sig_mm"}],
        },
        {"role": "user", "content": "next"},
    ]
    _, converted = convert_messages_to_anthropic(messages, base_url=url, model=model)
    assistant = next(m for m in converted if m["role"] == "assistant")
    assert [b.get("signature") for b in assistant["content"] if b.get("type") == "thinking"] == ["sig_mm"]
