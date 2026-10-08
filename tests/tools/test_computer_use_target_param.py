"""Behavioral tests for per-call ``computer_use(target=...)`` desktop routing."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import struct
import zlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tests.computer_use_fakes import NoopBackend, reset_backend
from tools.computer_use import cua_backend, cua_backend_capture, cua_backend_driver, tool as cu_tool
from tools.computer_use.backend import CaptureResult, ComputerUseProvider
from tools.computer_use.schema import COMPUTER_USE_SCHEMA


def _png_b64(seed: int = 1) -> str:
    width = height = 32
    raw = b"".join(
        b"\x00" + bytes(((x + y + seed) % 256) for x in range(width * 3))
        for y in range(height)
    )

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


class _TargetedNoopBackend(NoopBackend):
    def __init__(self, permission_mode: str = "standard", target: str | None = None) -> None:
        super().__init__()
        self.permission_mode = permission_mode
        self.target = target
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True


@pytest.fixture(autouse=True)
def _clean_cua_caches():
    reset_backend()
    yield
    reset_backend()


def test_base_schema_omits_target_and_uses_unified_device_surface(monkeypatch, tmp_path):
    from hermes_yaml import safe_dump
    from tools.schemas import get_tool_definitions
    from tools.toolsets import agent_tool_surface

    props = COMPUTER_USE_SCHEMA["parameters"]["properties"]
    assert "target" not in props

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(safe_dump({
        "devices": {
            "saren": {"label": "Pocket 4 KDE", "ssh": "saren", "computer_use": True},
            "lucent-win": {"label": "Vivobook Win11", "computer_use": True},
            "pixel10": {"label": "Pixel 10 Hitohira", "ssh": "hitohira"},
            "oneplus": {"label": "OnePlus 15T Hitohira", "ssh": "hitohira-op"},
        },
    }), encoding="utf-8")
    monkeypatch.setattr(cu_tool, "check_computer_use_requirements", lambda: True)
    agent = SimpleNamespace(
        platform="cli", model="m", provider="p", session_id="s1", pass_session_id=False,
        enabled_toolsets=["terminal", "file", "computer_use"], disabled_toolsets=None,
    )
    defs = get_tool_definitions(enabled_toolsets=["terminal", "file", "computer_use"], quiet_mode=True)
    surface = agent_tool_surface(agent, defs)
    by_name = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in surface}
    assert by_name["terminal"]["device"]["enum"] == ["agent", "oneplus", "pixel10", "saren"]
    assert by_name["read_file"]["device"]["enum"] == ["agent", "oneplus", "pixel10", "saren"]
    assert by_name["computer_use"]["device"]["enum"] == ["agent", "lucent-win", "saren"]


def test_session_target_isolation_placeholder_normalization_and_release(monkeypatch):
    created: list[_TargetedNoopBackend] = []

    def make_backend(mode: str, target: str | None = None) -> _TargetedNoopBackend:
        b = _TargetedNoopBackend(mode, target=target)
        created.append(b)
        return b

    monkeypatch.setattr(cu_tool, "_new_backend", make_backend)

    default_b = cu_tool._get_backend("s1")
    empty_b = cu_tool._get_backend("s1", target="")
    blank_b = cu_tool._get_backend("s1", target="   ")
    kde_b = cu_tool._get_backend("s1", target="remote-kde")
    win_b = cu_tool._get_backend("s1", target="remote-win")
    other_sid_b = cu_tool._get_backend("s10", target="remote-kde")

    assert empty_b is default_b
    assert blank_b is default_b
    assert kde_b is not default_b
    assert win_b is not default_b
    assert win_b is not kde_b
    assert other_sid_b is not kde_b

    assert default_b.target is None
    assert kde_b.target == "remote-kde"
    assert win_b.target == "remote-win"

    # Legacy default key stays bare sid; targeted keys use sid + NUL + target.
    assert cu_tool._backends["s1"] is default_b
    assert cu_tool._backends["s1\x00remote-kde"] is kde_b
    assert cu_tool._backends["s1\x00remote-win"] is win_b
    assert cu_tool._backend_call_locks["s1"] is not cu_tool._backend_call_locks["s1\x00remote-kde"]

    assert cu_tool.release_computer_use_session("s1") is True
    assert default_b.stopped is True
    assert kde_b.stopped is True
    assert win_b.stopped is True
    # Prefix-neighbor session "s10" must remain untouched.
    assert other_sid_b.stopped is False
    assert "s10\x00remote-kde" in cu_tool._backends
    assert cu_tool.release_computer_use_session("s1") is False


def test_screenshot_dedup_is_isolated_per_target_and_cleared_on_compaction(monkeypatch):
    monkeypatch.setattr(cu_tool, "_should_route_through_aux_vision", lambda: False)
    monkeypatch.setattr(cu_tool, "_persist_capture_image", lambda cap: None)

    frame = CaptureResult(
        mode="som", width=32, height=32, png_b64=_png_b64(7),
        elements=[], app="Chrome", window_title="Tab",
    )

    first_default = cu_tool._capture_response(frame, session_id="s1", target=None)
    second_default = cu_tool._capture_response(frame, session_id="s1", target="")
    first_remote = cu_tool._capture_response(frame, session_id="s1", target="remote-kde")
    second_remote = cu_tool._capture_response(frame, session_id="s1", target="remote-kde")

    assert isinstance(first_default, dict) and first_default.get("_multimodal") is True
    assert isinstance(second_default, str) and json.loads(second_default)["screen_unchanged"] is True
    # Identical app/window/pixels on another target desktop must still deliver its screenshot.
    assert isinstance(first_remote, dict) and first_remote.get("_multimodal") is True
    assert isinstance(second_remote, str) and json.loads(second_remote)["screen_unchanged"] is True

    cu_tool.reset_screenshot_dedup("s1")
    after_reset_default = cu_tool._capture_response(frame, session_id="s1", target=None)
    after_reset_remote = cu_tool._capture_response(frame, session_id="s1", target="remote-kde")
    assert isinstance(after_reset_default, dict) and after_reset_default.get("_multimodal") is True
    assert isinstance(after_reset_remote, dict) and after_reset_remote.get("_multimodal") is True


def test_provider_create_backend_compatibility_with_and_without_target_kwarg(monkeypatch):
    class LegacyProvider(ComputerUseProvider):
        name = "legacy"

        def create_backend(self, *, permission_mode: str):
            return _TargetedNoopBackend(permission_mode=permission_mode)

    monkeypatch.setattr("plugins.computer_use.get_active_provider", lambda: LegacyProvider())
    legacy = cu_tool._new_backend("standard", target="remote-kde")
    assert isinstance(legacy, _TargetedNoopBackend)
    assert legacy.target is None

    from plugins.computer_use.cua import CuaDriverProvider

    monkeypatch.setattr("plugins.computer_use.get_active_provider", lambda: CuaDriverProvider())
    cua_b = cu_tool._new_backend("standard", target="remote-kde")
    assert isinstance(cua_b, cua_backend.CuaDriverBackend)
    assert cua_b.target == "remote-kde"


def test_cua_target_env_propagates_to_contract_manifest_mcp_and_cli(monkeypatch, tmp_path):
    seen_probes: list[tuple[list[str], str | None]] = []
    wrapper = tmp_path / "cua-driver"
    wrapper.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    wrapper.chmod(0o755)
    wrapper_str = str(wrapper)

    manifest_json = json.dumps({
        "schema_version": "1",
        "binary_version": "0.49.9",
        "mcp_invocation": {"command": wrapper_str, "args": ["mcp"]},
        "subcommands": [
            {"name": "mcp", "args": [{"name": "--socket"}, {"name": "--grant"}]},
            {
                "name": "serve",
                "args": [
                    {"name": "--socket"},
                    {"name": "--permission-mode"},
                    {"name": "--capability-manifest"},
                    {"name": "--approve-capability-manifest"},
                    {"name": "--embedded"},
                ],
            },
            {"name": "stop", "args": [{"name": "--socket"}]},
        ],
    })

    def fake_run(argv, **kwargs):
        env = kwargs.get("env") or {}
        seen_probes.append((list(argv), env.get("CUA_TARGET")))
        if argv[1:] == ["manifest"]:
            return SimpleNamespace(returncode=0, stdout=manifest_json, stderr="")
        if argv[1:] == ["--help"]:
            return SimpleNamespace(returncode=0, stdout="Usage: cua-driver --no-overlay\n", stderr="")
        if argv[1:3] == ["call", "list_windows"]:
            return SimpleNamespace(returncode=0, stdout='{"windows": []}', stderr="")
        raise AssertionError(f"unexpected subprocess.run argv: {argv}")

    monkeypatch.delenv("CUA_TARGET", raising=False)
    monkeypatch.setenv("HERMES_CUA_DRIVER_CMD", wrapper_str)
    monkeypatch.setattr(cua_backend, "_cua_no_overlay", lambda: True)
    monkeypatch.setattr("subprocess.run", fake_run)

    status = cua_backend_driver.cua_driver_runtime_contract_status(target="remote-kde")
    assert status["ready"] is True
    assert seen_probes[-1] == ([wrapper_str, "manifest"], "remote-kde")

    backend = cua_backend.CuaDriverBackend(permission_mode="standard", target="remote-kde")
    captured_mcp: dict[str, object] = {}

    async def drive_lifecycle():
        def capture_params(**kwargs):
            captured_mcp.update(kwargs)
            return MagicMock()

        with patch("mcp.StdioServerParameters", side_effect=capture_params), \
             patch("mcp.client.stdio.stdio_client") as stdio_client, \
             patch("mcp.ClientSession") as client_session:
            stdio_client.return_value.__aenter__ = AsyncMock(return_value=(MagicMock(), MagicMock()))
            stdio_client.return_value.__aexit__ = AsyncMock(return_value=None)
            live_session = MagicMock()
            live_session.initialize = AsyncMock()
            live_session.list_tools = AsyncMock(return_value=MagicMock(tools=[]))
            client_session.return_value.__aenter__ = AsyncMock(return_value=live_session)
            client_session.return_value.__aexit__ = AsyncMock(return_value=None)

            async def stop_when_ready():
                while backend._session._shutdown_event is None:
                    await asyncio.sleep(0)
                backend._session._shutdown_event.set()

            stop_task = asyncio.create_task(stop_when_ready())
            try:
                await backend._session._lifecycle_coro()
            finally:
                await stop_task

    asyncio.run(drive_lifecycle())

    assert captured_mcp["command"] == wrapper_str
    assert captured_mcp["args"] == ["mcp", "--no-overlay"]
    assert captured_mcp["env"]["CUA_TARGET"] == "remote-kde"

    backend._session._call_tool_via_cli("list_windows", {}, timeout=5.0)
    assert seen_probes[-1][0][:3] == [wrapper_str, "call", "list_windows"]
    assert seen_probes[-1][1] == "remote-kde"

    # Default (no target) must NOT inject CUA_TARGET.
    default_env = cua_backend.cua_driver_child_env(base_env={"PATH": "/usr/bin"}, target=None)
    assert "CUA_TARGET" not in default_env


def test_no_overlay_probe_cache_is_isolated_per_target(monkeypatch):
    calls: list[str | None] = []

    def fake_run(argv, **kwargs):
        target = (kwargs.get("env") or {}).get("CUA_TARGET")
        calls.append(target)
        if argv[1:] == ["manifest"]:
            return SimpleNamespace(
                returncode=0,
                stdout='{"mcp_invocation":{"command":"/wrapper/cua-driver","args":["mcp"]}}',
                stderr="",
            )
        if argv[1:] == ["--help"]:
            out = "Usage: cua-driver --no-overlay\n" if target == "remote-kde" else "Usage: cua-driver\n"
            return SimpleNamespace(returncode=0, stdout=out, stderr="")
        raise AssertionError(f"unexpected argv: {argv}")

    monkeypatch.setattr(cua_backend, "_cua_no_overlay", lambda: True)
    monkeypatch.setattr("subprocess.run", fake_run)

    _, args_kde = cua_backend_driver._resolve_mcp_invocation("/wrapper/cua-driver", target="remote-kde")
    _, args_win = cua_backend_driver._resolve_mcp_invocation("/wrapper/cua-driver", target="remote-win")

    assert args_kde == ["mcp", "--no-overlay"]
    assert args_win == ["mcp"]
    assert calls.count("remote-kde") == 2  # manifest + --help once
    assert calls.count("remote-win") == 2  # manifest + --help once (not poisoned by remote-kde)


def test_device_capability_gating_refuses_mismatched_tools(monkeypatch, tmp_path):
    from hermes_yaml import safe_dump
    from tools.user_device.dispatch import device_dispatch

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(safe_dump({
        "devices": {
            "saren": {"ssh": "saren", "computer_use": True},
            "lucent-win": {"computer_use": True},
            "pixel10": {"ssh": "hitohira"},
        },
    }), encoding="utf-8")
    monkeypatch.setattr(cu_tool, "_new_backend", lambda mode, target=None: _TargetedNoopBackend(mode, target))

    # CUA-only device rejected on terminal; SSH-only device rejected on computer_use.
    err_term = json.loads(device_dispatch(
        "terminal", {"command": "ls", "device": "lucent-win"}, {"task_id": "t1"}, "tc1",
        lambda a, kw: json.dumps({"ok": True}),
    ))
    assert "not supported for terminal" in err_term["error"]

    err_cua = json.loads(device_dispatch(
        "computer_use", {"action": "list_apps", "device": "pixel10"}, {"task_id": "t1"}, "tc2",
        lambda a, kw: cu_tool.handle_computer_use(a, **kw),
    ))
    assert "not supported for computer_use" in err_cua["error"]

    ok_cua = json.loads(device_dispatch(
        "computer_use", {"action": "list_apps", "device": "lucent-win"}, {"task_id": "t1", "session_id": "s1"}, "tc3",
        lambda a, kw: cu_tool.handle_computer_use(a, **kw),
    ))
    assert "error" not in ok_cua
    assert cu_tool._backends["s1\x00lucent-win"].target == "lucent-win"


def test_remote_target_ignores_local_human_lease_but_default_call_is_refused(monkeypatch):
    from bots.desktop.lease import HumanHasControl
    from tools.user_device.binding import bind_process_owner

    monkeypatch.setattr(cu_tool, "_new_backend", lambda mode, target=None: _TargetedNoopBackend(mode, target))
    with patch("bots.desktop.lease.assert_agent_may_act", side_effect=HumanHasControl("human")) as lease, \
         patch("bots.desktop.runtime.ensure_started_for_tool") as start:
        with bind_process_owner("chat-1", machine_id="remote-kde"):
            remote = json.loads(cu_tool.handle_computer_use({"action": "list_apps"}))
        assert "error" not in remote
        lease.assert_not_called()
        start.assert_not_called()
        local = json.loads(cu_tool.handle_computer_use({"action": "list_apps"}))
        assert local["code"] == "human_has_control"


def test_remote_target_skips_embedded_daemon_and_local_host_probes(monkeypatch, tmp_path):
    from tools.user_device.binding import bind_process_owner

    # 1. Remote target skips _EmbeddedCuaDaemon even in unrestricted mode, while local/caon keeps it.
    remote_unrestricted = cua_backend.CuaDriverBackend(permission_mode="unrestricted", target="remote-win")
    local_unrestricted = cua_backend.CuaDriverBackend(permission_mode="unrestricted", target="local")
    caon_unrestricted = cua_backend.CuaDriverBackend(permission_mode="unrestricted", target="caon")
    assert remote_unrestricted._embedded_daemon is None
    assert local_unrestricted._embedded_daemon is not None
    assert caon_unrestricted._embedded_daemon is not None

    # 2. Remote target display identity stays stable across local Bot Desktop DISPLAY changes.
    (tmp_path / "bot-desktop").mkdir(parents=True)
    (tmp_path / "bot-desktop" / "env").write_text("DISPLAY=:41\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("bots.desktop.runtime._launcher_pid", lambda: 1)

    started_bot_desktop: list[bool] = []
    monkeypatch.setattr("bots.desktop.runtime.ensure_started_for_tool", lambda: started_bot_desktop.append(True))
    monkeypatch.setattr(cu_tool, "_new_backend", lambda mode, target=None: _TargetedNoopBackend(mode, target=target))

    with bind_process_owner("chat-1", machine_id="remote-kde"):
        out1 = json.loads(cu_tool.handle_computer_use({"action": "list_apps"}, session_id="s1"))
    assert "error" not in out1
    assert started_bot_desktop == []
    first_remote_backend = cu_tool._backends["s1\x00remote-kde"]

    (tmp_path / "bot-desktop" / "env").write_text("DISPLAY=:42\n", encoding="utf-8")
    with bind_process_owner("chat-1", machine_id="remote-kde"):
        out2 = json.loads(cu_tool.handle_computer_use({"action": "list_apps"}, session_id="s1"))
    assert "error" not in out2
    assert cu_tool._backends["s1\x00remote-kde"] is first_remote_backend

    # 3. Remote target skips local xprop and local loginctl probes.
    xprop_called = False

    def boom_xprop():
        nonlocal xprop_called
        xprop_called = True
        return 999

    monkeypatch.setattr(cua_backend_capture, "_linux_x11_active_window_id", boom_xprop)
    windows = [
        {"app_name": "dolphin", "pid": 10, "window_id": 100, "off_screen": False, "title": "Files", "z_index": 0},
        {"app_name": "konsole", "pid": 11, "window_id": 999, "off_screen": False, "title": "Shell", "z_index": 0},
    ]
    picked = cua_backend_capture._select_capture_target(windows, app_requested=False, remote_target=True)
    assert xprop_called is False
    assert picked["window_id"] == 100

    monkeypatch.setattr(cua_backend, "_linux_session_locked", lambda: (_ for _ in ()).throw(AssertionError("local loginctl called")))
    reason = cua_backend._empty_discovery_reason(target="remote-kde")
    assert "remote target" in reason
