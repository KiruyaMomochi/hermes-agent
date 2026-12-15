"""Foreground terminal media must be removed before capture windowing and spill."""
import json
import shlex
import sys
from pathlib import Path

import pytest

from terminal_backends.local import LocalEnvironment


def python_command(code):
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"


@pytest.fixture(autouse=True)
def isolated_media_home(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("truncated_prefix", ["\x1b]1337;File=inline=1:", "\x1b_Ga=T;"])
def test_inline_media_never_reaches_window_or_spill(tmp_path, truncated_prefix):
    env = LocalEnvironment(cwd=str(tmp_path))
    code = (
        "import sys; "
        "sys.stdout.write('before\\n' + 'ordinary text\\n' * 6000); "
        "sys.stdout.write('\\x1b]1337;File=inline=1:' + 'QUFB' * 100000 + '\\a'); "
        "sys.stdout.write('\\x1b_Ga=T;' + 'QUFB' * 100000 + '\\x1b\\\\'); "
        f"sys.stdout.write({truncated_prefix!r} + 'QUFB' * 100000)"
    )
    result = env.execute(python_command(code) + "; cd /; (exit 7)", bounded_capture=True)
    assert result["returncode"] == 7
    assert result["cwd"] == "/"
    assert "QUFB" not in result["output"]
    spill = Path(result["full_output_path"]).read_text()
    assert "QUFB" not in spill
    assert "inline media sequence omitted" in spill
    assert "truncated media sequence" in result["output"]
    assert "__HERMES_" not in spill


@pytest.mark.platforms("linux")
def test_registry_attaches_only_this_calls_regular_drop_files(tmp_path, monkeypatch):
    from PIL import Image
    from tools import terminal_tool as terminal
    from tools.registry import registry
    from tools import vision_tools

    env = LocalEnvironment(cwd=str(tmp_path))
    monkeypatch.setattr(terminal, "_acquire_env", lambda *a, **kw: env)
    monkeypatch.setattr(vision_tools, "_should_use_native_vision_fast_path", lambda: True)
    source = tmp_path / "source.png"
    Image.new("RGB", (20, 10), "blue").save(source)
    code = (
        "import os, pathlib, shutil; "
        "d = pathlib.Path(os.environ['HITOMI_DROP']); d.mkdir(parents=True); "
        f"shutil.copyfile({str(source)!r}, d / '1-screen.png'); "
        f"shutil.copyfile({str(source)!r}, d.parent / 'secret'); "
        f"(d / 'link.png').symlink_to({str(source)!r}); "
        "print('\\x1b]1337;File=drop=1-screen.png;inline=1\\a' "
        "+ '\\x1b]1337;File=drop=../secret\\a' "
        "+ '\\x1b]1337;File=drop=link.png\\a')"
    )
    result = registry.dispatch("terminal", {"command": python_command(code)})
    assert isinstance(result, dict), result
    assert result["_multimodal"] is True
    text = json.loads(result["text_summary"])["output"]
    assert "[hitomi://" in text and "/1 | " in text
    assert "⟦hitomi:" not in text
    assert sum(p["type"] == "image_url" for p in result["content"]) == 1


def test_execute_code_rpc_gets_text_with_the_image_path(tmp_path, monkeypatch):
    """The sandbox RPC writes ``resp + "\\n"`` to the script socket, so an envelope dict there
    killed the RPC thread and hung the cell until its 300s timeout. Scripts get the text result;
    the marker still names the file, and no embed slot is spent on an image nobody sees."""
    from PIL import Image
    from tools import terminal_tool as terminal
    from tools import vision_tools
    from tools import vision_tools_history_budget as budget
    from tools.code_execution_rpc import dispatch_sandbox_call

    env = LocalEnvironment(cwd=str(tmp_path))
    monkeypatch.setattr(terminal, "_acquire_env", lambda *a, **kw: env)
    monkeypatch.setattr(vision_tools, "_should_use_native_vision_fast_path", lambda: True)
    source = tmp_path / "source.png"
    Image.new("RGB", (20, 10), "blue").save(source)
    code = (
        "import os, pathlib, shutil; "
        "d = pathlib.Path(os.environ['HITOMI_DROP']); d.mkdir(parents=True); "
        f"shutil.copyfile({str(source)!r}, d / '1-screen.png'); "
        "print('\\x1b]1337;File=drop=1-screen.png;inline=1\\a')"
    )
    with budget._repeat_lock:
        budget._repeat_counts.clear()
    result = dispatch_sandbox_call("terminal", {"command": python_command(code)}, task_id="rpc")
    assert isinstance(result, str), result
    output = json.loads(result)["output"]
    assert "[hitomi://" in output and output.rstrip("]").endswith("1-screen.png")
    assert not budget._repeat_counts


def test_sandboxed_local_shell_gets_no_host_drop(tmp_path):
    """``SandboxedShell`` inherits LocalEnvironment but declares no host filesystem: a host
    ``~/scratch/hitomi`` path would not exist inside its sandbox, so no drop is offered."""
    from terminal_backends.plugin import SandboxedShell

    assert LocalEnvironment(cwd=str(tmp_path))._foreground_media_drop()
    assert object.__new__(SandboxedShell)._foreground_media_drop() == ""


def test_media_controls_and_truncated_kitty_across_chunks():
    from terminal_backends.media import StreamingMediaEater
    eater = StreamingMediaEater()
    stream = ("s" * 4095 + "\x1b]1337;CurrentDir=/tmp\a"
              "\x1b]1337;SetUserVar=x=QUFB\x1b\\"
              "\x1b]1337;File=inline=0:QUFB\a"
              "\x1b_Gq=2\x1b\\"
              "\x1b]1337;File=drop=1-shot.png\x1b\\"
              "\x1b_Ga=T;" + "QUFB" * 100000 + "\x1b[31mrecovered"
              "\x1b_Ga=T;" + "QUFB" * 100000)
    text = "".join(eater.feed(stream[i:i + 4096]) for i in range(0, len(stream), 4096)) + eater.finish()
    assert "QUFB" not in text
    assert "CurrentDir" not in text and "SetUserVar" not in text
    assert "⟦hitomi:drop=1-shot.png⟧" in text
    assert "recovered" in text
    assert text.count("truncated media sequence") == 2
    assert eater.drops == {"1-shot.png"}


@pytest.mark.platforms("linux")
def test_per_run_env_overrides_snapshot_without_persisting(tmp_path):
    env = LocalEnvironment(cwd=str(tmp_path))
    env.init_session()
    code = ("import os; s = os.fstat(1); "
            "assert os.environ['HITOMI_PIPE'] == f'{s.st_dev}:{s.st_ino}'; "
            "print(os.environ['HITOMI_DROP'])")
    # Even a snapshot from an older harness must not override the new run.
    with Path(env._snapshot_path).open("a") as snapshot:
        snapshot.write("\nexport HITOMI_DROP=/stale HITOMI_PIPE=stale\n")
    first = env.execute(python_command(code), bounded_capture=True)
    second = env.execute(python_command(code), bounded_capture=True)
    assert first["returncode"] == second["returncode"] == 0
    a, b = Path(first["output"].strip()), Path(second["output"].strip())
    assert a != b and a.parent == tmp_path / "scratch/hitomi/runs"
    assert not a.exists() and not b.exists()
    assert "HITOMI_" not in Path(env._snapshot_path).read_text()


@pytest.mark.platforms("linux")
def test_direct_terminal_tool_remains_json_string(tmp_path, monkeypatch):
    from tools import terminal_tool as terminal
    env = LocalEnvironment(cwd=str(tmp_path))
    monkeypatch.setattr(terminal, "_acquire_env", lambda *a, **kw: env)
    result = terminal.terminal_tool(command='mkdir -p "$HITOMI_DROP"; printf plain')
    assert isinstance(result, str)
    assert json.loads(result)["output"] == "plain"
    assert not list((tmp_path / "scratch/hitomi/runs").iterdir())
