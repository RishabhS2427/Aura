from typing import Optional

from agents.planner import (
    AgentPlan,
    AgentPlanner,
)
from runtime.agent_loop import (
    AgentLoop,
)


class PlanningRuntime:
    """
    Connects agent planning with the existing AgentLoop.
    """

    def __init__(
        self,
        planner: AgentPlanner,
        agent_loop: AgentLoop,
        max_actions: int = 8,
    ) -> None:
        if max_actions <= 0:
            raise ValueError(
                "max_actions must be greater than 0."
            )

        self.planner = planner
        self.agent_loop = agent_loop
        self.max_actions = max_actions

    def run(
        self,
        prompt: str,
        context: Optional[str] = None,
    ):
        plan = self.planner.create_plan(
            prompt=prompt,
            context=context,
        )

        if len(plan.actions) > self.max_actions:
            raise ValueError(
                "Plan contains {} actions, "
                "maximum allowed is {}.".format(
                    len(plan.actions),
                    self.max_actions,
                )
            )

        return self.agent_loop.run(
            plan.actions
        )