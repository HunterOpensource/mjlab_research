"""Tests for the environment listing command."""

import sys

from mjlab.scripts import list_envs


def test_list_envs_cli_exits_successfully(monkeypatch, capsys):
  monkeypatch.setattr(list_envs, "list_tasks", lambda: ["Walk", "Balance"])
  monkeypatch.setattr(sys, "argv", ["list-envs", "--keyword", "walk"])

  assert list_envs.main() is None
  output = capsys.readouterr().out
  assert "Walk" in output
  assert "Balance" not in output
