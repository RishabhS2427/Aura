from typing import Iterable, List

from agents.agent import (
    AgentAction,
    AgentResult,
)
from runtime.agent_runtime import (
    AgentRuntime,
)


class AgentLoop:
    """
    Executes a sequence of agent actions.
    """

    def __init__(
        self,
        runtime: AgentRuntime,
    ) -> None:
        self.runtime = runtime

    def run(
        self,
        actions: Iterable[AgentAction],
    ) -> List[AgentResult]:
        results: List[AgentResult] = []

        for action in actions:
            result = self.runtime.execute(
                action
            )

            results.append(result)

            if result.error is not None:
                break

        return results