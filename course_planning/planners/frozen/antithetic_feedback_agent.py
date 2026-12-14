"""Use mirrored policy noise together with a real-forecast feedback score."""

from planners.frozen.antithetic_policy_agent import AntitheticPolicyPlanningAgent
from planners.frozen.residual_feedback_agent import ResidualFeedbackPlanningAgent


class AntitheticFeedbackPlanningAgent(AntitheticPolicyPlanningAgent, ResidualFeedbackPlanningAgent):
    """Use the sampling and scoring changes in one shared 32-proposal batch."""
