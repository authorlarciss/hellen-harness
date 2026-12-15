"""tau/iota: отпечаток контекста детерминирован."""

from __future__ import annotations

from hellen_harness.psi.contracts.iota import frame_id


def test_frame_is_deterministic_and_sensitive() -> None:
    first = frame_id(
        session_id="s-1",
        role="hellen://axis/entity/r",
        role_rev=3,
        user_turn_id="t-1",
        user_text="hello",
        history_ids=("t-0",),
    )
    second = frame_id(
        session_id="s-1",
        role="hellen://axis/entity/r",
        role_rev=3,
        user_turn_id="t-1",
        user_text="hello",
        history_ids=("t-0",),
    )
    assert first == second
    assert first.startswith("sha256:")
    assert (
        frame_id(
            session_id="s-1",
            role="hellen://axis/entity/r",
            role_rev=3,
            user_turn_id="t-1",
            user_text="other",
            history_ids=("t-0",),
        )
        != first
    )
    assert (
        frame_id(
            session_id="s-1",
            role="hellen://axis/entity/r",
            role_rev=4,
            user_turn_id="t-1",
            user_text="hello",
            history_ids=("t-0",),
        )
        != first
    )
