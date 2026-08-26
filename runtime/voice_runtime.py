from agents.agent import AgentAction
from runtime.agent_runtime import (
    AgentRuntime,
)


class VoiceRuntime:
    """
    Converts transcribed user text into an Agent Runtime
    interaction.

    This is intentionally a thin adapter. Natural-language
    planning will remain part of the model/agent layer.
    """

    def __init__(
        self,
        agent_runtime: AgentRuntime,
    ) -> None:
        self.agent_runtime = (
            agent_runtime
        )

    def handle_action(
        self,
        action: AgentAction,
    ) -> str:
        result = self.agent_runtime.execute(
            action
        )

        if result.error is not None:
            return (
                "I couldn't complete that request: "
                + result.error
            )

        if result.result is None:
            return "The request completed without a result."

        return str(result.result)