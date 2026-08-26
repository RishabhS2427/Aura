from typing import Any, Dict

from skills.skill import SkillDefinition


class SkillRegistry:
    """
    Registry for AURA skills.
    """

    def __init__(self) -> None:
        self._skills: Dict[
            str,
            SkillDefinition,
        ] = {}

    def register(
        self,
        skill: SkillDefinition,
    ) -> None:
        name = skill.name.strip()

        if name in self._skills:
            raise ValueError(
                "Skill already registered: {}".format(
                    name
                )
            )

        self._skills[name] = skill

    def get(
        self,
        name: str,
    ) -> SkillDefinition:
        name = name.strip()

        if name not in self._skills:
            raise KeyError(
                "Unknown skill: {}".format(
                    name
                )
            )

        return self._skills[name]

    def list_skills(self) -> Dict[
        str,
        SkillDefinition,
    ]:
        return dict(self._skills)

    def execute(
        self,
        name: str,
        arguments: Dict[str, Any],
    ) -> Any:
        if not isinstance(arguments, dict):
            raise TypeError(
                "Skill arguments must be a dictionary."
            )

        skill = self.get(name)

        return skill.function(
            **arguments
        )