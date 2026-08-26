from dataclasses import dataclass
from typing import Dict, List, Optional

from agents.agent import AgentAction


@dataclass(frozen=True)
class AgentPlan:
    """
    A sequence of actions selected for a task.
    """

    actions: List[AgentAction]

    def __post_init__(self) -> None:
        if not isinstance(self.actions, list):
            raise TypeError(
                "actions must be a list."
            )


class AgentPlanner:
    """
    Executes a planning strategy supplied by the caller.

    The actual LLM-based planning logic will be connected later.
    """

    def __init__(
        self,
        planner_function,
    ) -> None:
        if not callable(planner_function):
            raise TypeError(
                "planner_function must be callable."
            )

        self.planner_function = (
            planner_function
        )

    def create_plan(
        self,
        prompt: str,
        context: Optional[str] = None,
    ) -> AgentPlan:
        if not prompt.strip():
            raise ValueError(
                "prompt cannot be empty."
            )

        actions = self.planner_function(
            prompt,
            context,
        )

        if not isinstance(actions, list):
            raise TypeError(
                "planner_function must return a list."
            )

        return AgentPlan(
            actions=actions
        )