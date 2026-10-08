"""Saved SSH machines and desktop targets the agent may run tools on via ``device="<id>"``.

Reads both the shared machine registry (``hermes_cli.gateway_connections``, exposing ``kind="ssh"``
entries opted in with ``agentExec: true``) and ``devices:`` in ``config.yaml`` (which can enable
``ssh`` shell/file tools and/or ``computer_use`` ``CUA_TARGET`` per device). Pinned onto the agent
on first read so mid-session edits never mutate the agent's tool schemas or cached system prompt.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Mapping, Optional

from hermes_cli.gateway_connections import read_registry
from hermes_cli.gateway_connections_normalize import RESERVED_DEVICE_NAMES
from hermes_cli.gateway_connections_ssh_transport import SshReachError, validate_key_path, validate_ssh_target

logger = logging.getLogger(__name__)
_DEVICE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$")


def _validate_ssh_fields(mid: str, host: str, user: str, port: int, key_path: str) -> bool:
    try:
        validate_ssh_target(host, user, port)
        if key_path:
            validate_key_path(key_path)
        return True
    except SshReachError as exc:
        logger.warning("Skipping unsafe SSH machine %r: %s", mid, exc)
        return False


def _machine_entry(entry: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    if entry.get("kind") != "ssh" or entry.get("agentExec") is not True:
        return None
    mid = str(entry.get("id") or "").strip()
    host = str(entry.get("host") or "").strip()
    if not mid or not host or mid in RESERVED_DEVICE_NAMES:
        return None
    user = str(entry.get("user") or "").strip()
    try:
        port = int(entry.get("port") or 22)
    except (TypeError, ValueError):
        return None
    key_path = str(entry.get("keyPath") or "").strip()
    if not _validate_ssh_fields(mid, host, user, port, key_path):
        return None
    label = " ".join(str(entry.get("label") or mid).split()) or mid
    return {"id": mid, "label": label, "host": host, "user": user, "port": port, "key_path": key_path,
            "cua_target": None}


def _config_device_entry(raw_id: Any, spec: Any) -> Optional[dict[str, Any]]:
    mid = str(raw_id or "").strip()
    if not mid or mid in RESERVED_DEVICE_NAMES or not _DEVICE_ID_RE.match(mid):
        return None
    if isinstance(spec, str):
        spec = {"ssh": spec}
    if not isinstance(spec, Mapping) or spec.get("enabled") is False:
        return None
    label = " ".join(str(spec.get("label") or mid).split()) or mid
    host = user = key_path = ""
    port = 22
    ssh_cfg = spec.get("ssh")
    if ssh_cfg is True:
        host = mid
    elif isinstance(ssh_cfg, str) and ssh_cfg.strip():
        host = ssh_cfg.strip()
    elif isinstance(ssh_cfg, Mapping):
        host = str(ssh_cfg.get("host") or mid).strip()
        user = str(ssh_cfg.get("user") or "").strip()
        try:
            port = int(ssh_cfg.get("port") or 22)
        except (TypeError, ValueError):
            return None
        key_path = str(ssh_cfg.get("key_path") or ssh_cfg.get("keyPath") or "").strip()
    if host and not _validate_ssh_fields(mid, host, user, port, key_path):
        host = user = key_path = ""
        port = 22
    cua_raw = spec.get("computer_use")
    cua_target: Optional[str] = None
    if cua_raw is True:
        cua_target = mid
    elif isinstance(cua_raw, str) and cua_raw.strip():
        cua_target = cua_raw.strip()
    if not host and not cua_target:
        return None
    return {"id": mid, "label": label, "host": host, "user": user, "port": port, "key_path": key_path,
            "cua_target": cua_target}


def list_configured_devices() -> tuple[dict[str, Any], ...]:
    """Merged device entries from ``gateway-connections.json`` and ``config.yaml`` ``devices:``, sorted by id."""
    by_id: dict[str, dict[str, Any]] = {}
    try:
        registry = read_registry()
        for entry in (registry.get("connections") or ()):
            if isinstance(entry, Mapping) and (item := _machine_entry(entry)) is not None:
                by_id[item["id"]] = item
    except Exception:
        logger.debug("Could not read saved machines for agent device list", exc_info=True)
    try:
        from hermes_cli.config import load_config_readonly
        raw_devices = (load_config_readonly() or {}).get("devices")
        if isinstance(raw_devices, Mapping):
            for raw_id, spec in raw_devices.items():
                if (item := _config_device_entry(raw_id, spec)) is not None:
                    by_id[item["id"]] = item
    except Exception:
        logger.debug("Could not read config.yaml devices block", exc_info=True)
    return tuple(by_id[k] for k in sorted(by_id))


def agent_configured_devices(agent: Any) -> tuple[dict[str, Any], ...]:
    """All configured devices *agent* was built with, pinned on first read."""
    if "agent_configured_devices" not in getattr(agent, "__dict__", {}):
        devices = list_configured_devices()
        try:
            agent.agent_configured_devices = devices
        except AttributeError:
            return devices
    raw = getattr(agent, "agent_configured_devices", ())
    return tuple(raw) if isinstance(raw, (list, tuple)) else ()


def list_agent_machines() -> tuple[dict[str, Any], ...]:
    """Enabled SSH shell/file machines, sorted by id."""
    return tuple(item for item in list_configured_devices() if item.get("host"))


def list_cua_machines() -> tuple[dict[str, Any], ...]:
    """Enabled ``computer_use`` desktop targets, sorted by id."""
    return tuple(item for item in list_configured_devices() if item.get("cua_target"))


def agent_machines(agent: Any) -> tuple[dict[str, Any], ...]:
    """The enabled SSH machines *agent* was built with, pinned on first read."""
    if "agent_machines" not in getattr(agent, "__dict__", {}):
        machines = tuple(item for item in agent_configured_devices(agent) if item.get("host"))
        try:
            agent.agent_machines = machines
        except AttributeError:
            return machines
    raw = getattr(agent, "agent_machines", ())
    return tuple(raw) if isinstance(raw, (list, tuple)) else ()


def agent_cua_machines(agent: Any) -> tuple[dict[str, Any], ...]:
    """The enabled ``computer_use`` devices *agent* was built with, pinned on first read."""
    if "agent_cua_machines" not in getattr(agent, "__dict__", {}):
        machines = tuple(item for item in agent_configured_devices(agent) if item.get("cua_target"))
        try:
            agent.agent_cua_machines = machines
        except AttributeError:
            return machines
    raw = getattr(agent, "agent_cua_machines", ())
    return tuple(raw) if isinstance(raw, (list, tuple)) else ()


def find_agent_machine(device_id: str) -> Optional[dict[str, Any]]:
    """The enabled SSH machine matching *device_id*, else None."""
    for machine in list_agent_machines():
        if machine["id"] == device_id:
            return machine
    return None


def machine_target(machine: Mapping[str, Any]) -> str:
    """Human-readable ``[user@]host[:port]`` summary for *machine*."""
    host = str(machine.get("host") or "")
    user = str(machine.get("user") or "")
    port = int(machine.get("port") or 22)
    base = f"{user}@{host}" if user else host
    return f"{base}:{port}" if port != 22 else base


def ssh_machine_overrides(machine: Mapping[str, Any]) -> dict[str, Any]:
    """Per-task terminal overrides that bind a task to *machine* over SSH without syncing local Hermes state."""
    return {
        "env_type": "ssh",
        "ssh_host": str(machine["host"]),
        "ssh_user": str(machine.get("user") or ""),
        "ssh_port": int(machine.get("port") or 22),
        "ssh_key": str(machine.get("key_path") or ""),
        "ssh_sync_files": False,
        "ssh_passthrough_env": False,
        "ssh_allow_empty_user": True,
    }
