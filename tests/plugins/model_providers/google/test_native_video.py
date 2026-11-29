"""Video bytes stay stateless on proxy and direct Gemini routes."""
import pytest


@pytest.mark.parametrize('model', ['gemini-2.5-flash', 'gemini-3-pro', 'gemini-4-argon'])
def test_user_and_tool_video_inline_data(model):
    from plugins.model_providers.google.native_adapter import build_gemini_request
    part = {'type': 'video_url', 'video_url': {'url': 'data:video/webm;base64,dmlkZW8='}}
    rows = [
        {'role': 'user', 'content': [part]},
        {'role': 'assistant', 'tool_calls': [{'id': 'v', 'type': 'function', 'function': {'name': 'video_analyze', 'arguments': '{}'}}]},
        {'role': 'tool', 'tool_call_id': 'v', 'content': [{'type': 'text', 'text': 'Loaded'}, part]},
    ]
    contents = build_gemini_request(messages=rows, model=model)['contents']
    expected = {'inlineData': {'mimeType': 'video/webm', 'data': 'dmlkZW8='}}
    assert contents[0]['parts'] == [expected]
    assert expected in contents[-1]['parts']
    result = next(p['functionResponse'] for p in contents[-1]['parts'] if 'functionResponse' in p)
    assert result['response'] == {'output': 'Loaded'}
    assert 'parts' not in result


def test_interactions_preserves_video_bytes():
    from plugins.model_providers.google.interactions import build_input_steps
    steps, _ = build_input_steps([{'role': 'user', 'content': [
        {'type': 'video_url', 'video_url': {'url': 'data:video/mp4;base64,dmlkZW8='}},
    ]}])
    assert steps[0]['content'] == [{'type': 'video', 'mime_type': 'video/mp4', 'data': 'dmlkZW8='}]


def test_custom_proxy_client_sends_stateless_video():
    import httpx
    import json
    from providers import get_provider_profile
    requests = []
    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={'candidates': [{'content': {'role': 'model', 'parts': [{'text': 'watched'}]}, 'finishReason': 'STOP'}]})
    profile = get_provider_profile('gemini')
    client = profile.create_client(api_key='test-key', base_url='https://ai.example.test/genai/v1beta',
                                   http_client=httpx.Client(transport=httpx.MockTransport(respond)))
    try:
        result = client.chat.completions.create(model='gemini-4-argon', messages=[{'role': 'user', 'content': [
            {'type': 'video_url', 'video_url': {'url': 'data:video/mp4;base64,dmlkZW8='}},
        ]}])
        assert result.choices[0].message.content == 'watched'
        assert len(requests) == 1
        assert str(requests[0].url) == 'https://ai.example.test/genai/v1beta/models/gemini-4-argon:generateContent'
        payload = json.loads(requests[0].content)
        assert payload['contents'][0]['parts'] == [{'inlineData': {'mimeType': 'video/mp4', 'data': 'dmlkZW8='}}]
        assert 'fileData' not in str(payload)
    finally:
        client.close()
