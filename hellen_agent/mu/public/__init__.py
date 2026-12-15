"""Версия рантайма и контракты, на которые он рассчитан."""

from __future__ import annotations

__version__ = "0.1.0"

#: Поверхность самого рантайма.
CONTRACT_VERSION = 1

#: Контракт модели, с которым собран рантайм.
AXIS_CONTRACT = "10"

#: Контракт летописи, с которым собран рантайм.
LEDGER_CONTRACT = "1"

__all__ = ["AXIS_CONTRACT", "CONTRACT_VERSION", "LEDGER_CONTRACT", "__version__"]
