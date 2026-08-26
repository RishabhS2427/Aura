from typing import Any, Dict, Optional

from agents.agent import (
    AgentAction,
    AgentResult,
)
from memory.memory import MemoryStore
from skills.registry import SkillRegistry
from tools.registry import ToolRegistry


class AgentRuntime:
    """
    Coordinates AURA's memory, skills, and tools.
    """

    def __init__(
        self,
        memory: MemoryStore,
        skills: SkillRegistry,
        tools: ToolRegistry,
    ) -> None:
        self.memory = memory
        self.skills = skills
        self.tools = tools

    def execute(
        self,
        action: AgentAction,
    ) -> AgentResult:
        try:
            if action.action_type == "tool":
                result = self.tools.execute(
                    action.name,
                    action.arguments,
                )

            elif action.action_type == "skill":
                result = self.skills.execute(
                    action.name,
                    action.arguments,
                )

            elif action.action_type == "memory_get":
                memory = self.memory.get(
                    action.name
                )

                result = (
                    None
                    if memory is None
                    else memory.value
                )

            elif action.action_type == "memory_set":
                result = self.memory.set(
                    action.name,
                    str(
                        action.arguments["value"]
                    ),
                )

            else:
                raise ValueError(
                    "Unsupported agent action type: {}".format(
                        action.action_type
                    )
                )

            return AgentResult(
                action=action,
                result=result,
            )

        except Exception as exc:
            return AgentResult(
                action=action,
                result=None,
                error=str(exc),
            )