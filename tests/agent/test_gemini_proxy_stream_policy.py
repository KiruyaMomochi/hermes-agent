"""The streaming-policy refactor must keep Gemini proxies on their native wire."""
from types import SimpleNamespace

from agent.request_compat import apply_stream_policy


def test_native_proxy_does_not_receive_openai_stream_usage():
    agent = SimpleNamespace(provider="gemini", model="gemini-4-carbon", base_url="https://proxy.example/gemini/v1beta")
    request = {"stream": True}
    apply_stream_policy(request, agent)
    assert "stream_options" not in request


def test_explicit_openai_proxy_keeps_stream_usage():
    agent = SimpleNamespace(provider="gemini", model="gemini-4-carbon", base_url="https://proxy.example/gemini/v1beta/openai")
    request = {"stream": True}
    apply_stream_policy(request, agent)
    assert request["stream_options"] == {"include_usage": True}
