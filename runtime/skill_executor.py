from typing import Any, Dict

from skills.registry import SkillRegistry


class SkillExecutor:
    """
    Executes registered AURA skills.
    """

    def __init__(
        self,
        registry: SkillRegistry,
    ) -> None:
        self.registry = registry

    def execute(
        self,
        skill_name: str,
        arguments: Dict[str, Any],
    ) -> Any:
        return self.registry.execute(
            skill_name,
            arguments,
        )
