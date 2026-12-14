"""Generate PLANNERS.md from the presets and recorded trials."""
from collections import Counter, defaultdict
import csv

from planners.registry import catalog, resolve
from scripts.course import COURSE_REVISION, ROOT


def source(design):
    if design.family == 'course' or design.agent == 'GoalPlanningAgent':
        base = 'https://github.com/GMLR-Penn/cis6280-final-project'
        return f'{base}/blob/{COURSE_REVISION}/assignment/training/planning/agent.py'
    return f'planners/{design.family}/{design.module}.py'


def markdown():
    counts = Counter()
    for group in ['continuation', 'frozen']:
        with (ROOT/'results'/group/'runs.csv').open() as f:
            counts.update(row['planner'] for row in csv.DictReader(f) if row['planner'])

    sections = defaultdict(list)
    for name, entry in catalog().items():
        design = resolve(name, allow_stereo=True)
        section = {
            'course': 'Course baselines', 'continuation': 'Early campaigns',
            'frozen': 'Frozen models', 'stereo': 'Excluded stereo controllers',
        }[design.family]
        if name.endswith('_graph'):
            section = 'Fixed-shape CUDA variants'
        if design.diagnostic:
            section = 'Action diagnostics'
        sections[section].append(
            f'| [`{name}`]({source(design)}) | {design.max_candidates} | {counts[name]} | {entry["description"]} |'
        )
    lines = ['# Planner index', '',
             'Select a name to open its implementation. Inspect a resolved configuration with '
             '`python -m scripts.evaluate --planner NAME --dry-run`.', '',
             'Slots include remembered plans at the default budget. Trial counts cover all recorded budgets, '
             'including screens and unfinished runs. Zero means there is no trial indexed by that exact name. '
             'See [early trials](results/continuation/runs.csv) and [later trials](results/frozen/runs.csv) '
             'for settings and scores. The [benchmark tables](README.md) distinguish full evaluations.', '']
    for title, rows in sections.items():
        lines.extend([f'## {title}', '', '| Name and source | Slots | Trials | Design |',
                      '| --- | ---: | ---: | --- |', *rows, ''])
    return '\n'.join(lines)


if __name__ == '__main__':
    (ROOT/'PLANNERS.md').write_text(markdown())
