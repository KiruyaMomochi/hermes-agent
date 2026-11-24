"""Custom Gemini endpoints keep the native wire, audio and long-decode budgets."""

import json

import httpx
import pytest

from agent.auxiliary_client import _is_gemini_native_route
from agent.gemini_urls import is_gemini_openai_compat_base_url, is_native_gemini_route
from agent.transports.chat_completions import ChatCompletionsTransport
from providers import get_provider_profile


@pytest.mark.parametrize("provider", ["gemini", "google", "google-gemini", "google-ai-studio"])
@pytest.mark.parametrize("base", ["https://ai.example.test/genai/v1beta", "https://proxy.example/v1beta"])
@pytest.mark.parametrize("auxiliary", [False, True])
def test_proxy_native_wire_audio_and_long_decode(provider, base, auxiliary):
    profile = get_provider_profile(provider)
    assert is_native_gemini_route(base, provider)
    assert _is_gemini_native_route(provider, base)
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={"candidates": [{
            "content": {"role": "model", "parts": [{"text": "heard"}]}, "finishReason": "STOP",
        }]})

    http = httpx.Client(transport=httpx.MockTransport(respond))
    client = profile.create_client(api_key="test-key", base_url=base, http_client=http, auxiliary_chain=auxiliary)
    try:
        messages = [{"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": "T2dnUw==", "format": "ogg"}},
        ]}]
        kwargs = ChatCompletionsTransport().build_kwargs(
            model="gemini-4-argon", messages=messages, tools=None,
            provider_profile=profile, provider_name=provider, base_url=base,
            reasoning_config={"enabled": True, "effort": "xhigh"},
            extra_body_additions={"tags": ["must-not-leak"], "reasoning": {"enabled": True}},
        )
        assert kwargs["extra_body"]["max_output_tokens"] == 262144
        assert set(kwargs["extra_body"]) == {"thinking_config", "max_output_tokens"}
        response = client.chat.completions.create(**kwargs)
        assert response.choices[0].message.content == "heard"
        assert len(requests) == 1
        assert str(requests[0].url).startswith(base + "/models/gemini-4-argon:generateContent")
        body = json.loads(requests[0].content)
        assert body["contents"][0]["parts"] == [
            {"inlineData": {"mimeType": "audio/ogg", "data": "T2dnUw=="}},
        ]
        assert body["generationConfig"]["maxOutputTokens"] == 262144
        assert "thinkingConfig" in body["generationConfig"]
    finally:
        client.close()


@pytest.mark.parametrize("base", [
    "https://ai.example.test/genai/v1beta/openai/",
    "https://proxy.example/endpoints/openapi",
    "https://aiplatform.googleapis.com/v1/projects/p/locations/global/endpoints/openapi",
])
def test_explicit_compatibility_paths_never_create_native_client(base):
    profile = get_provider_profile("gemini")
    assert not is_native_gemini_route(base, "gemini")
    assert not _is_gemini_native_route("gemini", base)
    assert profile.create_client(api_key="test-key", base_url=base) is None
    extras = profile.build_extra_body(
        base_url=base, model="gemini-4-argon", reasoning_config={"enabled": True, "effort": "xhigh"},
    )
    assert "max_output_tokens" not in extras
    if is_gemini_openai_compat_base_url(base):
        assert "thinking_config" in extras["extra_body"]["google"]


def test_non_gemini_provider_on_unknown_proxy_stays_openai():
    assert not is_native_gemini_route("https://proxy.example/v1", "openai")
