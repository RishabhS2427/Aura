import pytest

from skills.examples import arithmetic
from skills.registry import SkillRegistry
from skills.skill import SkillDefinition
from runtime.skill_executor import SkillExecutor


def create_registry() -> SkillRegistry:
    registry = SkillRegistry()

    registry.register(
        SkillDefinition(
            name="arithmetic",
            description=(
                "Perform arithmetic operations."
            ),
            function=arithmetic,
        )
    )

    return registry


def test_skill_definition() -> None:
    skill = SkillDefinition(
        name="arithmetic",
        description="Perform arithmetic.",
        function=arithmetic,
    )

    assert skill.name == "arithmetic"
    assert callable(skill.function)


def test_empty_skill_name_is_rejected() -> None:
    with pytest.raises(ValueError):
        SkillDefinition(
            name="",
            description="Perform arithmetic.",
            function=arithmetic,
        )


def test_empty_skill_description_is_rejected() -> None:
    with pytest.raises(ValueError):
        SkillDefinition(
            name="arithmetic",
            description="",
            function=arithmetic,
        )


def test_skill_registry_registration() -> None:
    registry = create_registry()

    assert "arithmetic" in registry.list_skills()


def test_duplicate_skill_registration_is_rejected() -> None:
    registry = create_registry()

    with pytest.raises(ValueError):
        registry.register(
            SkillDefinition(
                name="arithmetic",
                description="Another arithmetic skill.",
                function=arithmetic,
            )
        )


def test_skill_execution() -> None:
    registry = create_registry()

    result = registry.execute(
        "arithmetic",
        {
            "operation": "add",
            "a": 2,
            "b": 3,
        },
    )

    assert result == 5


def test_skill_multiply() -> None:
    registry = create_registry()

    result = registry.execute(
        "arithmetic",
        {
            "operation": "multiply",
            "a": 4,
            "b": 5,
        },
    )

    assert result == 20


def test_unknown_skill_is_rejected() -> None:
    registry = create_registry()

    with pytest.raises(KeyError):
        registry.execute(
            "unknown",
            {},
        )


def test_skill_executor() -> None:
    registry = create_registry()

    executor = SkillExecutor(
        registry
    )

    result = executor.execute(
        "arithmetic",
        {
            "operation": "add",
            "a": 10,
            "b": 20,
        },
    )

    assert result == 30