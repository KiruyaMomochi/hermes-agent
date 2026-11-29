"""Desktop history renders native video as a stable placeholder, never base64."""
import tui_gateway.server as srv


def test_history_video_placeholder():
    part = {'type': 'video_url', 'video_url': {'url': 'data:video/mp4;base64,dmlkZW8='}}
    assert srv._content_display_text(part) == '[video]'
    assert srv._coerce_message_text([part]).strip() == '[video]'
