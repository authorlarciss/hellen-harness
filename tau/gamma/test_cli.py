"""tau/gamma: внешнее представление."""

from __future__ import annotations

import pytest

from hellen_harness.gamma.public.cli import main


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip()
