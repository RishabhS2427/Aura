import pytest

from workforce.worker import WorkerDefinition
from workforce.workforce import Workforce


def research_worker(
    topic: str,
) -> str:
    return "Research result for: {}".format(
        topic
    )


def coding_worker(
    language: str,
) -> str:
    return "Code result for: {}".format(
        language
    )


def create_workforce() -> Workforce:
    workforce = Workforce()

    workforce.register(
        WorkerDefinition(
            name="research",
            description="Perform research work.",
            function=research_worker,
        )
    )

    workforce.register(
        WorkerDefinition(
            name="coding",
            description="Perform coding work.",
            function=coding_worker,
        )
    )

    return workforce

def test_worker_registration() -> None:
    workforce = create_workforce()

    workers = workforce.list_workers()

    assert "research" in workers
    assert "coding" in workers

def test_duplicate_worker_registration_is_rejected() -> None:
    workforce = create_workforce()

    with pytest.raises(ValueError):
        workforce.register(
            WorkerDefinition(
                name="research",
                description="Another research worker.",
                function=research_worker,
            )
        )

def test_duplicate_worker_registration_is_rejected() -> None:
    workforce = create_workforce()

    with pytest.raises(ValueError):
        workforce.register(
            WorkerDefinition(
                name="research",
                description="Another research worker.",
                function=research_worker,
            )
        )

def test_unknown_worker_is_rejected() -> None:
    workforce = create_workforce()

    with pytest.raises(KeyError):
        workforce.get("unknown")

def test_worker_execution() -> None:
    workforce = create_workforce()

    result = workforce.execute(
        "research",
        {
            "topic": "AURA",
        },
    )

    assert result == (
        "Research result for: AURA"
    )

def test_multiple_workers() -> None:
    workforce = create_workforce()

    results = workforce.execute_all(
        [
            (
                "research",
                {
                    "topic": "AURA",
                },
            ),
            (
                "coding",
                {
                    "language": "Python",
                },
            ),
        ]
    )

    assert results == [
        "Research result for: AURA",
        "Code result for: Python",
    ]

def test_empty_worker_name_is_rejected() -> None:
    with pytest.raises(ValueError):
        WorkerDefinition(
            name="",
            description="Research.",
            function=research_worker,
        )


def test_empty_worker_description_is_rejected() -> None:
    with pytest.raises(ValueError):
        WorkerDefinition(
            name="research",
            description="",
            function=research_worker,
        )

