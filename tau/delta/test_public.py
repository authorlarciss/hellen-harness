"""tau/delta: публичная поверхность модуля импортируется."""

from __future__ import annotations

import importlib


def test_public_importable() -> None:
    module = importlib.import_module("hellen_harness.delta.public")
    assert module.__doc__
