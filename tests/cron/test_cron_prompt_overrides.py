"""Cron hint customization preserves the run-time line and stock fallback bytes."""

import json

import pytest

from cron import scheduler_prompt
from hermes_constants import get_hermes_home


@pytest.mark.parametrize("hint", ["Wake up", "Wake up\n", ""])
def test_cron_hint_override_is_separated_from_run_time(hint, monkeypatch):
    (get_hermes_home() / "prompt_overrides.yaml").write_text(
        json.dumps({"CRON_SYSTEM_HINT": hint}), encoding="utf-8",
    )
    monkeypatch.setattr(scheduler_prompt, "_run_time_line", lambda job: "[run time]\n\n")
    expected_hint = hint + ("\n" if hint and not hint.endswith("\n") else "")
    assert scheduler_prompt._build_job_prompt({"prompt": "Check status"}) == (
        expected_hint + "[run time]\n\nCheck status"
    )


@pytest.mark.parametrize("values", [{}, {"CRON_SYSTEM_HINT": None}, {"CRON_SYSTEM_HINT": 42}])
def test_cron_missing_or_invalid_override_keeps_stock_bytes(values, monkeypatch):
    (get_hermes_home() / "prompt_overrides.yaml").write_text(json.dumps(values), encoding="utf-8")
    monkeypatch.setattr(scheduler_prompt, "_run_time_line", lambda job: "[run time]\n\n")
    assert scheduler_prompt._build_job_prompt({"prompt": "Check status"}) == (
        scheduler_prompt._CRON_HINT + "[run time]\n\nCheck status"
    )
