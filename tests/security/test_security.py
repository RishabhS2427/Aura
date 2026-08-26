import pytest

from security.errors import (
    PermissionDeniedError,
)
from security.guard import SecurityGuard
from security.policy import (
    SecurityPolicy,
)


def create_policy() -> SecurityPolicy:
    return SecurityPolicy(
        allowed_tools=frozenset({
            "add",
        }),
        allowed_skills=frozenset({
            "arithmetic",
        }),
        allow_memory_read=True,
        allow_memory_write=True,
    )


def test_allowed_tool() -> None:
    guard = SecurityGuard(
        create_policy()
    )

    guard.check_tool("add")


def test_disallowed_tool() -> None:
    guard = SecurityGuard(
        create_policy()
    )

    with pytest.raises(
        PermissionDeniedError
    ):
        guard.check_tool("shell")


def test_allowed_skill() -> None:
    guard = SecurityGuard(
        create_policy()
    )

    guard.check_skill(
        "arithmetic"
    )


def test_disallowed_skill() -> None:
    guard = SecurityGuard(
        create_policy()
    )

    with pytest.raises(
        PermissionDeniedError
    ):
        guard.check_skill(
            "arbitrary_skill"
        )


def test_memory_read_permission() -> None:
    guard = SecurityGuard(
        create_policy()
    )

    guard.check_memory_read()


def test_memory_write_permission() -> None:
    guard = SecurityGuard(
        create_policy()
    )

    guard.check_memory_write()


def test_memory_read_can_be_disabled() -> None:
    policy = SecurityPolicy(
        allowed_tools=frozenset(),
        allowed_skills=frozenset(),
        allow_memory_read=False,
        allow_memory_write=True,
    )

    guard = SecurityGuard(policy)

    with pytest.raises(
        PermissionDeniedError
    ):
        guard.check_memory_read()


def test_memory_write_can_be_disabled() -> None:
    policy = SecurityPolicy(
        allowed_tools=frozenset(),
        allowed_skills=frozenset(),
        allow_memory_read=True,
        allow_memory_write=False,
    )

    guard = SecurityGuard(policy)

    with pytest.raises(
        PermissionDeniedError
    ):
        guard.check_memory_write()