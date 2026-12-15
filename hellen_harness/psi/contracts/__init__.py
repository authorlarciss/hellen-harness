"""Контракты модулей для остальных.

Импортируются подмодулями: `psi.contracts.alpha`, `psi.contracts.beta`.
Агрегата здесь нет намеренно: `from . import alpha, beta, ...` в этом файле
создаёт цикл импортов при первом же обращении из модуля.
"""

from __future__ import annotations
