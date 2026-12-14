"""Names and total trajectory budgets for goal-policy samplers."""

VARIANTS = ('continuation', 'midpoint', 'timed', 'clean_prefix', 'antithetic', 'antithetic_feedback')
MIRRORED = ('antithetic', 'antithetic_feedback')


def validate_budget(variant, candidates):
    if variant not in VARIANTS:
        raise ValueError(f'Unknown transfer planner {variant}')
    if type(candidates) is not int or not 1 <= candidates <= 32:
        raise ValueError('Transfer planners take 1 to 32 candidates')
    if variant == 'continuation' and candidates < 3:
        raise ValueError('Continuation needs at least 3 slots including one retained plan')
    if variant in MIRRORED and candidates % 2:
        raise ValueError('Antithetic pairs require an even candidate count')
    if variant == 'clean_prefix' and candidates % 8:
        raise ValueError('CleanPrefix needs 8, 16, 24 or 32 candidates to split across four parents')
