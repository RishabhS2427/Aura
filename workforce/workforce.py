from typing import Any, Dict, Iterable, List

from workforce.worker import WorkerDefinition


class Workforce:
    """
    Coordinates multiple specialized workers.
    """

    def __init__(self) -> None:
        self._workers: Dict[
            str,
            WorkerDefinition,
        ] = {}

    def register(
        self,
        worker: WorkerDefinition,
    ) -> None:
        name = worker.name.strip()

        if name in self._workers:
            raise ValueError(
                "Worker already registered: {}".format(
                    name
                )
            )

        self._workers[name] = worker

    def get(
        self,
        name: str,
    ) -> WorkerDefinition:
        name = name.strip()

        if name not in self._workers:
            raise KeyError(
                "Unknown worker: {}".format(
                    name
                )
            )

        return self._workers[name]

    def list_workers(self) -> Dict[
        str,
        WorkerDefinition,
    ]:
        return dict(self._workers)

    def execute(
        self,
        worker_name: str,
        arguments: Dict[str, Any],
    ) -> Any:
        if not isinstance(arguments, dict):
            raise TypeError(
                "Worker arguments must be a dictionary."
            )

        worker = self.get(worker_name)

        return worker.function(
            **arguments
        )

    def execute_all(
        self,
        tasks: Iterable[
            tuple[str, Dict[str, Any]]
        ],
    ) -> List[Any]:
        results: List[Any] = []

        for worker_name, arguments in tasks:
            results.append(
                self.execute(
                    worker_name,
                    arguments,
                )
            )

        return results