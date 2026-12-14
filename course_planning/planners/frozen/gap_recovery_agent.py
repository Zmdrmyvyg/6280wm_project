"""Combine gap-dependent waypoint timing with policy-noise recovery."""

from planners.frozen.gap_timed_goal_agent import GapTimedGoalPlanningAgent
from planners.frozen.recovery_noise_agent import RecoveryNoisePlanningAgent


class GapRecoveryPlanningAgent(RecoveryNoisePlanningAgent, GapTimedGoalPlanningAgent):
    """Allocate subgoal time by reference gap and broaden noise during a stall.

    The recovery class delegates goal scheduling to the gap-timed class via
    its regular superclass hooks. Both share one policy batch and world-model
    scoring pass at each decision.
    """
