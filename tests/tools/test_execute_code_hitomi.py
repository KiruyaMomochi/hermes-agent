"""Local session cells speak the foreground terminal's Hitomi drop protocol."""
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from terminal_backends.local import LocalEnvironment
from tools import code_execution_tool, terminal_media, terminal_tool, vision_tools
from tools.builtin.files.tracking import programmatic_file_read
from tools.code_kernel import KERNEL_RUNNER_SOURCE, shutdown_all_kernels
from tools.registry import registry


@pytest.fixture(autouse=True)
def local_kernel(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(code_execution_tool, "_load_config", lambda: {"mode": "strict", "timeout": 15})
    monkeypatch.setattr(vision_tools, "_should_use_native_vision_fast_path", lambda: True)
    Image.new("RGB", (20, 10), "blue").save(tmp_path / "source.png")
    shutdown_all_kernels()
    yield
    shutdown_all_kernels()


def cell(code):
    return registry.dispatch("execute_code", {"code": code}, task_id="cell-media", enabled_tools=["terminal"])


@pytest.mark.platforms("posix")
def test_profile_packages_are_kernel_only_not_project_interpreter_or_pythonpath(tmp_path, monkeypatch):
    import hermes_constants

    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp_path)
    packages = tmp_path / "code_packages" / sys.implementation.cache_tag
    packages.mkdir(parents=True)
    (packages / "local_eye.py").write_text("VALUE = 42", encoding="utf-8")
    deps = packages / "site-packages"
    deps.mkdir()
    (deps / "local_eye.py").write_text("VALUE = -1", encoding="utf-8")
    (deps / "local_dep.py").write_text("VALUE = 1", encoding="utf-8")
    (deps / "surprise.pth").write_text("import os; os.environ['PTH_RAN']='yes'", encoding="utf-8")
    result = json.loads(cell("""
import local_eye, local_dep, os, sys
assert not os.getenv('PTH_RAN') and 'HERMES_KERNEL_PACKAGES' not in os.environ
assert not set(sys.path[-2:]).intersection(os.getenv('PYTHONPATH', '').split(os.pathsep))
assert local_dep.VALUE == 1
print(local_eye.VALUE)
"""))
    assert result["status"] == "success" and result["output"].strip() == "42", result
    # Project interpreters often symlink the same Python. Do not compare realpaths.
    alias = tmp_path / "project-python"
    alias.symlink_to(sys.executable)
    monkeypatch.setattr(code_execution_tool, "_resolve_child_python", lambda *args: str(alias))
    result = json.loads(cell("import importlib.util; print(importlib.util.find_spec('local_eye'))"))
    assert result["status"] == "success" and result["output"].strip() == "None", result


def test_multiplexed_profiles_do_not_share_imports_or_state(tmp_path):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    def run(profile):
        home = tmp_path / profile
        packages = home / "code_packages" / sys.implementation.cache_tag
        packages.mkdir(parents=True, exist_ok=True)
        helper = packages / "profile_helper.py"
        if not helper.exists():
            helper.write_text(f"NAME = {profile!r}", encoding="utf-8")
        token = set_hermes_home_override(home)
        try:
            return json.loads(cell("import profile_helper; print(profile_helper.NAME)"))
        finally:
            reset_hermes_home_override(token)

    alpha, beta, again = run("alpha"), run("beta"), run("alpha")
    assert [r["output"].strip() for r in (alpha, beta, again)] == ["alpha", "beta", "alpha"]
    assert again["kernel"]["reused"] and not beta["kernel"]["reused"]


def emit(tmp_path):
    # The optional hitomi package isn't a Hermes dependency. Like hitomi.see(),
    # write a snapshot and emit its marker via fd 1, NOT Python's sys.stdout.
    return f"""
import os, shutil
from pathlib import Path
d = Path(os.environ['HITOMI_DROP'])
d.mkdir(parents=True)
shutil.copyfile({str(tmp_path / 'source.png')!r}, d / '1-image.png')
marker = b'\\x1b]1337;File=drop=1-image.png;type=image/png:\\x07'
os.write(1, marker)
"""


def test_cell_drop_is_fresh_even_after_error_and_native_gate_is_per_call(tmp_path, monkeypatch):
    monkeypatch.setenv("HITOMI_DROP", "stale")
    monkeypatch.setenv("HITOMI_PIPE", "stale")
    monkeypatch.setenv("HITOMI_REMOTE", "1")
    first = cell(emit(tmp_path) + """
s = os.fstat(1)
assert os.environ['HITOMI_PIPE'] == f'{s.st_dev}:{s.st_ino}'
assert 'HITOMI_REMOTE' not in os.environ
old = d
os.environ['HITOMI_DROP'] = 'changed'
raise ValueError('after snapshot')
""")
    assert isinstance(first, dict) and first["_multimodal"], first
    payload = json.loads(first["text_summary"])
    assert payload["status"] == "error" and "after snapshot" in payload["error"]
    assert "[hitomi://" in payload["output"] and "/1 | " in payload["output"]
    assert sum(part["type"] == "image_url" for part in first["content"]) == 1
    assert os.environ["HITOMI_DROP"] == os.environ["HITOMI_PIPE"] == "stale"

    # A stale frame has no authority to reuse the previous directory's file.
    second = json.loads(cell("assert str(old) != os.environ['HITOMI_DROP']; os.write(1, marker)"))
    assert second["kernel"]["reused"] and second["status"] == "success"
    assert "invalid drop reference" in second["output"]
    monkeypatch.setattr(vision_tools, "_should_use_native_vision_fast_path", lambda: False)
    third = json.loads(cell(emit(tmp_path)))
    assert "[hitomi://" in third["output"]
    assert third["output"] not in payload["output"]
    assert Path(third["output"].split(" | ")[1].strip("]\n")).is_file()


def test_runner_restores_only_the_scoped_environment_between_cells(tmp_path, monkeypatch):
    # A fresh override in the next cell would hide a missing restore. Inspect the
    # child after the runner sees EOF, outside the dynamic scope of any cell.
    monkeypatch.setenv("HERMES_KERNEL_SENTINEL", "test-runner")
    monkeypatch.setenv("HITOMI_DROP", "previous")
    monkeypatch.setenv("HITOMI_REMOTE", "1")
    monkeypatch.delenv("HITOMI_PIPE", raising=False)
    monkeypatch.delenv("HITOMI_REMOTE_PIPE", raising=False)
    request = {"hitomi_drop": str(tmp_path / "cell"), "code": """
import os, atexit, json
def report():
    keys = ('HITOMI_DROP', 'HITOMI_PIPE', 'HITOMI_REMOTE', 'HITOMI_REMOTE_PIPE', 'MY_CELL_STATE')
    print(json.dumps([os.getenv(key) for key in keys]))
atexit.register(report)
os.environ['HITOMI_REMOTE_PIPE'] = 'written by user code'
os.environ['MY_CELL_STATE'] = 'persists'
del os.environ['HITOMI_DROP']
raise RuntimeError('after env change')
"""}
    proc = subprocess.run([sys.executable, "-c", KERNEL_RUNNER_SOURCE], cwd=tmp_path,
                          input=json.dumps(request) + "\n", capture_output=True, text=True, check=True, timeout=15)
    assert proc.stdout.endswith(json.dumps(["previous", None, "1", None, "persists"]) + "\n")


@pytest.mark.parametrize("size", [65_000, 1_050_000])
def test_media_precedes_both_stdout_caps_and_sanitizes_spills(tmp_path, size):
    result = cell(f"""
import os
print('ordinary text\\n' * ({size} // 10))
print('\\x1b]1337;File=inline=1:' + 'QUFB' * 20000 + '\\a')
os.write(1, b'\\x1b_Ga=T;' + b'QUFB' * 20000 + b'\\x1b\\\\')
os.write(1, b'raw text\\n' * 10000)
""" + emit(tmp_path) + """
shutil.copyfile(d / '1-image.png', d / '2-print.png')
print(marker.decode().replace('1-image.png', '2-print.png'))
os.write(1, marker)
print('tail\\n' * 12000)
""")
    assert isinstance(result, dict) and result["_multimodal"], result
    payload = json.loads(result["text_summary"])
    assert payload["status"] == "success" and payload["stdout_truncated"]
    assert sum(part["type"] == "image_url" for part in result["content"]) == 2
    assert payload["output"].count("[hitomi://") == 2
    assert "1-image.png" in payload["output"] and "2-print.png" in payload["output"]
    for text in (payload["output"], Path(payload["stdout_spill_path"]).read_text()):
        assert "QUFB" not in text and "\x1b" not in text and "⟦hitomi:" not in text
        assert "ordinary text" in text


def test_drop_or_embed_failure_does_not_break_the_kernel(tmp_path, monkeypatch):
    def unavailable(*args):
        raise RuntimeError("media unavailable")

    with monkeypatch.context() as m:
        m.setattr(terminal_media, "new_drop_path", unavailable)
        r = json.loads(cell("import os; x = 41; os.write(1, b'\\x1b]1337;File=inline=1:QUFB')"))
        assert r["status"] == "success" and "truncated media sequence" in r["output"]
        assert "QUFB" not in r["output"]
    monkeypatch.setattr(code_execution_tool, "_mcp_result_with_native_images", unavailable)
    result = json.loads(cell(emit(tmp_path) + "print(x + 1)"))
    assert result["status"] == "success" and result["kernel"]["reused"]
    assert "42" in result["output"] and "[hitomi://" in result["output"]


@pytest.mark.platforms("posix")
def test_only_parsed_regular_drops_attach_and_direct_and_programmatic_stay_json(tmp_path):
    code = emit(tmp_path) + """
(d / 'link.png').symlink_to(d / '1-image.png')
shutil.copyfile(d / '1-image.png', d / 'unannounced.png')
print('⟦hitomi:drop=unannounced.png⟧')
print('\\x1b]1337;File=drop=link.png:\\a\\x1b]1337;File=drop=../outside.png:\\a')
"""
    result = cell(code)
    assert isinstance(result, dict) and result["_multimodal"], result
    assert sum(part["type"] == "image_url" for part in result["content"]) == 1
    assert "invalid drop reference" in result["text_summary"]
    with programmatic_file_read():
        assert "[hitomi://" in json.loads(cell(code))["output"]
    assert "[hitomi://" in json.loads(code_execution_tool.execute_code(code, task_id="direct"))["output"]


@pytest.mark.platforms("linux")
def test_nested_terminal_does_not_attach_to_outer_cell(tmp_path, monkeypatch):
    # CellAuthority copies the calling context (including the outer image capture).
    env = LocalEnvironment(cwd=str(tmp_path))
    monkeypatch.setattr(terminal_tool, "_acquire_env", lambda *a, **kw: env)
    command = shlex.join([sys.executable, "-c", emit(tmp_path)])
    result = cell(f"from hermes_tools import terminal\nr = terminal({command!r})\nprint(r['output'])")
    payload = json.loads(result)
    assert payload["status"] == "success", payload
    assert "[hitomi://" in payload["output"]
