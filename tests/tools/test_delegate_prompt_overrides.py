"""Profile-authored child prompts apply even inside delegated child contexts."""

import json

import pytest

from agent.prompt_caching import apply_anthropic_cache_control
from hermes_constants import get_hermes_home
from agent.subagents.progress import (
    _COMPLETION_INSTRUCTIONS,
    _CONTEXT_FILES_INTRO,
    _LEAF_CHILDREN_NOTE,
    _NESTED_CHILDREN_NOTE,
    _ORCHESTRATOR_BLOCK,
    _build_child_system_prompt,
    child_task_message,
)


def _overrides(values):
    (get_hermes_home() / "prompt_overrides.yaml").write_text(json.dumps(values), encoding="utf-8")


@pytest.mark.parametrize("header", ["Background:\n", ""])
def test_child_task_headers_keep_the_cache_boundary(header):
    _overrides({"SUBAGENT_CONTEXT_HEADER": header, "SUBAGENT_TASK_HEADER": "\nRequest:\n"})
    context = "Shared brief " * 200
    prefix = f"{header}{context}\nRequest:\n"
    message = child_task_message("Find it", context)
    assert message == prefix + "Find it"
    planned = apply_anthropic_cache_control([
        {"role": "system", "content": "sys"}, {"role": "user", "content": message},
    ])
    assert planned[1]["content"][0]["text"] == prefix
    assert "cache_control" in planned[1]["content"][0]
    assert child_task_message("Find it", None) == "Find it"


@pytest.mark.parametrize("value", [None, 42, False])
def test_non_string_overrides_preserve_default_prompt(value, tmp_path, monkeypatch):
    monkeypatch.setattr("agent.prompt_builder.build_context_files_prompt", lambda **kw: "Rules")
    baseline = _build_child_system_prompt(workspace_path=str(tmp_path))
    assert baseline == "\n".join([
        "You are a focused subagent working on a specific delegated task.",
        f"\nWORKSPACE PATH:\n{tmp_path}\n"
        "Use this exact path for local repository/workdir operations unless the task explicitly says otherwise.",
        _CONTEXT_FILES_INTRO + "Rules", _COMPLETION_INSTRUCTIONS,
    ])
    keys = ("IDENTITY_PROMPT", "WORKSPACE_PATH_NOTE", "CONTEXT_FILES_INTRO",
            "COMPLETION_INSTRUCTIONS", "CONTEXT_HEADER", "TASK_HEADER")
    _overrides({f"SUBAGENT_{key}": value for key in keys})
    assert _build_child_system_prompt(workspace_path=str(tmp_path)) == baseline
    assert child_task_message("Goal", "Brief") == "CONTEXT:\nBrief\n\nTASK:\nGoal"


@pytest.mark.parametrize("template", ["{missing}", "{workspace_path", "{workspace_path:bad}"])
def test_invalid_workspace_template_keeps_default_note(template, tmp_path, monkeypatch):
    monkeypatch.setattr("agent.prompt_builder.build_context_files_prompt", lambda **kw: "")
    baseline = _build_child_system_prompt(workspace_path=str(tmp_path))
    _overrides({"SUBAGENT_WORKSPACE_PATH_NOTE": template})
    assert _build_child_system_prompt(workspace_path=str(tmp_path)) == baseline


def test_empty_strings_can_remove_child_scaffolding(tmp_path, monkeypatch):
    monkeypatch.setattr("agent.prompt_builder.build_context_files_prompt", lambda **kw: "Rules")
    keys = ("IDENTITY_PROMPT", "WORKSPACE_PATH_NOTE", "CONTEXT_FILES_INTRO",
            "COMPLETION_INSTRUCTIONS", "CONTEXT_HEADER", "TASK_HEADER")
    _overrides({f"SUBAGENT_{key}": "" for key in keys})
    assert _build_child_system_prompt(workspace_path=str(tmp_path)) == "\n\nRules\n"
    assert child_task_message("Goal", "Brief") == "BriefGoal"


def test_child_system_prompt_uses_profile_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_DELEGATED_CHILD_CONTEXT", "1")
    monkeypatch.setattr("agent.prompt_builder.build_context_files_prompt", lambda **kw: "Project rules")
    _overrides({
        "SUBAGENT_IDENTITY_PROMPT": "Welcome home",
        "SUBAGENT_WORKSPACE_PATH_NOTE": "\nWorkspace: {workspace_path}",
        "SUBAGENT_CONTEXT_FILES_INTRO": "\nLocal notes:\n",
        "SUBAGENT_COMPLETION_INSTRUCTIONS": "\nTell us what you found",
    })
    assert _build_child_system_prompt(workspace_path=str(tmp_path)) == (
        f"Welcome home\n\nWorkspace: {tmp_path}\n\nLocal notes:\nProject rules\n\nTell us what you found"
    )


def test_orchestrator_block_and_depth_overrides_and_fallbacks(tmp_path, monkeypatch):
    monkeypatch.setattr("agent.prompt_builder.build_context_files_prompt", lambda **kw: "")
    default_leaf = _build_child_system_prompt(role="orchestrator", max_spawn_depth=2, child_depth=1)
    assert _ORCHESTRATOR_BLOCK in default_leaf and _LEAF_CHILDREN_NOTE in default_leaf
    default_nested = _build_child_system_prompt(role="orchestrator", max_spawn_depth=3, child_depth=1)
    assert _NESTED_CHILDREN_NOTE in default_nested

    _overrides({"SUBAGENT_DEPTH_NOTE": "{missing}"})
    assert _build_child_system_prompt(role="orchestrator", max_spawn_depth=2, child_depth=1) == default_leaf

    _overrides({
        "SUBAGENT_IDENTITY_PROMPT": "Hi",
        "SUBAGENT_COMPLETION_INSTRUCTIONS": "Done",
        "SUBAGENT_ORCHESTRATOR_BLOCK": "\nYou also have delegate_task.\n",
        "SUBAGENT_DEPTH_NOTE": "Depth {child_depth}/{max_spawn_depth}: {child_note}",
        "SUBAGENT_LEAF_CHILDREN_NOTE": "next is leaf",
        "SUBAGENT_NESTED_CHILDREN_NOTE": "next can delegate",
    })
    assert _build_child_system_prompt(role="orchestrator", max_spawn_depth=2, child_depth=1) == (
        "Hi\nDone\n\nYou also have delegate_task.\nDepth 1/2: next is leaf"
    )
    assert _build_child_system_prompt(role="orchestrator", max_spawn_depth=3, child_depth=1) == (
        "Hi\nDone\n\nYou also have delegate_task.\nDepth 1/3: next can delegate"
    )
