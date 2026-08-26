from security.errors import (
    PermissionDeniedError,
)
from security.policy import (
    SecurityPolicy,
)


class SecurityGuard:
    """
    Enforces the AURA security policy.
    """

    def __init__(
        self,
        policy: SecurityPolicy,
    ) -> None:
        self.policy = policy

    def check_tool(
        self,
        name: str,
    ) -> None:
        if not self.policy.is_tool_allowed(name):
            raise PermissionDeniedError(
                "Tool execution denied: {}".format(
                    name
                )
            )

    def check_skill(
        self,
        name: str,
    ) -> None:
        if not self.policy.is_skill_allowed(name):
            raise PermissionDeniedError(
                "Skill execution denied: {}".format(
                    name
                )
            )

    def check_memory_read(self) -> None:
        if not self.policy.allow_memory_read:
            raise PermissionDeniedError(
                "Memory read denied."
            )

    def check_memory_write(self) -> None:
        if not self.policy.allow_memory_write:
            raise PermissionDeniedError(
                "Memory write denied."
            )