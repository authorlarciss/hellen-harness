"""tau/mu: версия пакета и контракты."""

from __future__ import annotations

import hellen_harness
from hellen_harness.psi.contracts.mu import (
    AXIS_CONTRACT,
    CONTRACT_VERSION,
    LEDGER_CONTRACT,
    __version__,
)


def test_version() -> None:
    assert __version__


def test_package_root_exports_version() -> None:
    assert hellen_harness.__version__ == __version__


def test_contract_versions() -> None:
    assert CONTRACT_VERSION == 1
    assert AXIS_CONTRACT == "11"
    assert LEDGER_CONTRACT == "1"
