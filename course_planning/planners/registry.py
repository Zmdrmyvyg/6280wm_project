"""Resolve named designs without importing the simulator or initializing CUDA."""
from dataclasses import dataclass
from difflib import get_close_matches
from functools import cache
from importlib import import_module
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASELINES = {
    'policy_only': {
        'module': 'agent', 'class': 'LatentPolicyAgent', 'config': {},
        'description': 'Course policy, one sample and no goal scoring.',
    },
    'goal': {
        'module': 'agent', 'class': 'GoalPlanningAgent', 'config': {'candidates': 16},
        'description': 'Course goal planner with terminal distance scoring.',
    },
}


@cache
def catalog():
    entries = {}
    for family in ('course', 'continuation', 'frozen'):
        presets = BASELINES if family == 'course' else json.loads((ROOT/family/'presets.json').read_text())
        for name, preset in presets.items():
            if name in entries:
                raise ValueError(f'Duplicate planner name {name}')
            group = 'stereo' if preset.get('archive') else family
            entries[name] = dict(preset, family=group)
    return entries


@dataclass(frozen=True)
class Design:
    name: str
    family: str
    module: str
    agent: str
    config: dict
    max_candidates: int
    historical: bool
    diagnostic: bool

    @property
    def kind(self):
        return 'df' if self.name == 'policy_only' else 'goal'

    def load(self):
        package = 'assignment.training.planning' if self.family == 'course' else f'planners.{self.family}'
        return getattr(import_module(f'{package}.{self.module}'), self.agent)


# Fixed-size solvers use explicit slices and CUDA graphs. Other planners only
# need a minimum number of slots for their auxiliary batch.
FIXED = {
    'executed_prefix_context', 'forecast_gated_prefix', 'forecast_handoff',
    'early_detour_commitment', 'warm_suffix', 'history_root_completion',
    'history_then_clean_prefix', 'wide_opening_clean_prefix',
}
MINIMUM = {
    'low_rank_cem': 18, 'reference_library': 24, 'temporal_noise': 13,
    'gradient_context': 12, 'gradient_noise': 12, 'stalled_gradient': 12,
    'branching_policy': 9, 'gap_recovery': 9, 'inverse_guided': 9,
    'memory_reconditioning': 9, 'recovery_noise': 9, 'reference_proposal': 9,
    'subgoal_replay': 9, 'terminal_rescue': 9, 'policy_mode': 5,
    'diffusion_continuation': 5, 'consensus': 4, 'policy_tail_continuation': 3,
    'latent_backtrack': 2, 'trajectory_continuation': 2, 'wrist_search': 2, 'mixed_solver': 2,
    'clean_prefix': 2, 'progress_switch': 2, 'midpoint_then_clean_prefix': 2,
}


def _resize(module, config, n):
    key = module.removesuffix('_agent')
    if (key in FIXED or 'graph' in key) and n != 32:
        raise ValueError(f'{key} uses a fixed batch of 32')
    minimum = max(MINIMUM.get(key, 1), config.get('consensus_top', 1))
    if n < minimum:
        raise ValueError(f'{key} requires at least {minimum} candidate slots')
    initial = config.get('initial_candidates')
    if initial is not None:
        config['initial_candidates'] = n if initial == config['candidates'] else (n + 1) // 2
    if key in {'clean_prefix', 'progress_switch', 'midpoint_then_clean_prefix'}:
        # A prefix group contains one original plan and equally many completions.
        remaining = n // 2
        config['initial_candidates'] = n - remaining
        parents = min(remaining, config.get('prefix_parents', 4))
        config['prefix_parents'] = max(p for p in range(1, parents + 1) if remaining % p == 0)
    elif key == 'mixed_solver':
        config['midpoint_candidates'] = n // 2
    elif key == 'wrist_search':
        config['anchors'] = n // 2
    config['candidates'] = n


def _reserved(module, config):
    if module == 'bank_continuation':
        return config.get('bank_size', 4)
    if module == 'refinement':
        return config.get('refinement_candidates', 8)
    return int(module.endswith('continuation'))


def resolve(name, num_candidate=None, *, historical=False, allow_stereo=False):
    entries = catalog()
    if name not in entries:
        similar = get_close_matches(name, entries, n=3)
        hint = f" Try {', '.join(similar)}." if similar else ''
        raise ValueError(f'Unknown planner {name!r}.{hint} See --list-planners.')
    entry = entries[name]
    group, module = entry['family'], entry['module']
    if group == 'stereo' and not allow_stereo:
        raise ValueError('Uses calibrated geometry and scripted actions. Requires --allow-stereo.')
    if historical and group != 'continuation':
        raise ValueError('--historical applies only to early campaign planners')
    if num_candidate is not None and (type(num_candidate) is not int or num_candidate < 1):
        raise ValueError('--num_candidate must be a positive integer')
    config = entry['config'].copy()
    if name == 'policy_only':
        if num_candidate not in (None, 1):
            raise ValueError('policy_only samples a single plan. Use goal for multiple proposals.')
        total = 1
    elif group == 'continuation':
        reserved = _reserved(module, config)
        fresh = config['candidates']
        if num_candidate is not None:
            fresh = num_candidate if historical else num_candidate - reserved
        if fresh < (2 if module == 'refinement' else 1):
            raise ValueError(f'{name} needs fresh proposals in addition to {reserved} reserved slots')
        if historical and fresh > 32 and not (name == 'continuation' and fresh in (64, 128)):
            raise ValueError('Only the archived continuation scaling series permits more than 32 fresh proposals')
        config['candidates'] = fresh
        total = fresh + reserved
    else:
        total = config.get('candidates', 32) if num_candidate is None else num_candidate
        if total != config.get('candidates'):
            _resize(module, config, total)
    if not historical and total > 32:
        raise ValueError('At most 32 total slots. Archived scaling used --historical to count fresh proposals.')
    return Design(name, group, module, entry['class'], config, total, historical,
                  entry.get('diagnostic', False))
