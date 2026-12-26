"""Ошибки рантайма: явные коды вместо молчаливых отказов."""

from __future__ import annotations

from enum import StrEnum


class ErrorCode(StrEnum):
    """Почему операция не выполнена."""

    SESSION_NOT_FOUND = "session_not_found"
    ROLE_NOT_FOUND = "role_not_found"
    POLICY_DENIED = "policy_denied"
    APPROVAL_REQUIRED = "approval_required"
    BUDGET_EXCEEDED = "budget_exceeded"
    ROLE_STORE = "role_store"
    RESPONDER = "responder"


class AgentError(Exception):
    """Базовая ошибка рантайма."""

    code: ErrorCode = ErrorCode.RESPONDER


class SessionNotFoundError(AgentError):
    """Сессии нет в летописи."""

    code = ErrorCode.SESSION_NOT_FOUND


class RoleNotFoundError(AgentError):
    """Роль отсутствует в модели."""

    code = ErrorCode.ROLE_NOT_FOUND


class PolicyDeniedError(AgentError):
    """Политика запрещает действие."""

    code = ErrorCode.POLICY_DENIED
    error_code = "permission_denied"


class ApprovalRequiredError(AgentError):
    """Политика требует approval, которого ещё нет."""

    code = ErrorCode.APPROVAL_REQUIRED

    def __init__(self, message: str, *, approval_id: str | None = None) -> None:
        self.approval_id = approval_id
        super().__init__(message)


class BudgetExceededError(AgentError):
    """Бюджет сессии исчерпан."""

    code = ErrorCode.BUDGET_EXCEEDED


class ResponderError(AgentError):
    """Responder не дал валидный ответ."""

    code = ErrorCode.RESPONDER


class RoleStoreError(AgentError):
    """Модель отвергла объект роли/политики."""

    code = ErrorCode.ROLE_STORE


__all__ = [
    "AgentError",
    "ApprovalRequiredError",
    "BudgetExceededError",
    "ErrorCode",
    "PolicyDeniedError",
    "RoleNotFoundError",
    "SessionNotFoundError",
    "ResponderError",
    "RoleStoreError",
]
