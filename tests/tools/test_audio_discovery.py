"""Native audio is discovered at ordinary schema startup, without a direct tool import."""
from tools.schemas import get_tool_definitions


def test_audio_available_after_builtin_discovery():
    definitions = get_tool_definitions(enabled_toolsets=["vision"], quiet_mode=True, skip_tool_search_assembly=True)
    assert "audio_listen" in {definition["function"]["name"] for definition in definitions}
