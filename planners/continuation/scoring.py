"""Candidate costs based on complete latent world-model rollouts."""


def trajectory_cost(predictions, goals, index, scoring):
    """Return a lower-is-better cost for each candidate rollout."""
    predictions = predictions.float()
    active_distance = (predictions - goals[index]).square().sum(-1)
    if scoring == 'ordered' and index + 1 < len(goals) and predictions.size(1) > 1:
        next_distance = (predictions - goals[index + 1]).square().sum(-1)
        # Pair each possible next-goal visit with the best earlier active-goal visit.
        earlier_active = active_distance[:, :-1].cummin(dim=1).values
        return (0.75 * earlier_active + 0.25 * next_distance[:, 1:]).amin(dim=1)

    return 0.5 * (active_distance[:, -1] + active_distance.amin(dim=1))
