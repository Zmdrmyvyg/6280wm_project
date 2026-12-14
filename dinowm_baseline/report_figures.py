"""Figures of the report (planners, compute, stages, prediction), from the evaluation results (CPU only).

    python dinowm_baseline/report_figures.py DATA figures

DATA holds eval_pipeline/: one folder per run of dinowm_baseline.evaluate_pipeline (seed*/scene*.json),
timing/ from dinowm_baseline/scripts/time_planners.sh, and prediction/val.json from
dinowm_baseline.compare_prediction. The figures are written to figures/ as PDF.

Means are over episodes (max_placed); intervals are 95% bootstrap intervals that resample scenes
(all policy seeds of a scene together), as in dinowm_baseline/compare_runs.py. Agent time is per
full episode: agent_s x 359 / ceil(steps / 5).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

E, OUT = Path(sys.argv[1])/'eval_pipeline', Path(sys.argv[2])
OUT.mkdir(exist_ok=True)

NOISE1, NOISE03 = 'tab:blue', 'tab:orange'  # sigma = 1 and sigma = 0.3 in every figure
FOURIER, DINOWM, GRAY = 'tab:green', 'tab:purple', '0.55'
COURSE_PLANNER, COURSE_POLICY = 1.41, 1.27  # the course's published baselines
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Nimbus Roman', 'Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 7,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.linewidth': .6, 'xtick.major.width': .6,
    'ytick.major.width': .6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
    'pdf.fonttype': 42})
rng = np.random.default_rng(0)


def episodes(run, scenes=None):
    rows = [json.loads(f.read_text()) for f in (E/run).glob('seed*/scene*.json')]
    return [r for r in rows if scenes is None or r['scene_seed'] in scenes]


def mean_ci(rows):
    peak = np.array([r['max_placed'] for r in rows], float)
    scene = np.unique([r['scene_seed'] for r in rows], return_inverse=True)[1]
    total, count = np.bincount(scene, peak), np.bincount(scene)
    pick = rng.integers(0, len(count), (4000, len(count)))
    return (peak.mean(), *np.percentile(total[pick].sum(1)/count[pick].sum(1), [2.5, 97.5]))


def full_episode_s(rows):
    return np.mean([r['agent_s']*359/np.ceil(r['steps']/5) for r in rows])


def agent_s(run):
    return full_episode_s([json.loads(f.read_text()) for f in (E/'timing'/run).rglob('scene*.json')])


def course_planner_s():
    run = sorted((E/'timing').glob('course_planner*'))[-1]
    rows = [e for f in run.glob('*.json') for e in json.loads(f.read_text())['episodes']]
    return full_episode_s(rows), len(rows)


def save(fig, name):
    fig.savefig(OUT/f'{name}.pdf', bbox_inches='tight', pad_inches=.02)
    plt.close(fig)


# =============================================================================== planners
planners = [('Policy\nalone', 'policy_only', 'policy_only_noise0.3'),
            ('CEM', 'fourier/cem', 'fourier/cem_noise0.3'),
            ('SQP', 'fourier/sqp', 'fourier/sqp_noise0.3'),
            ('SQP+\nTVLQR', 'fourier/sqp_tvlqr', 'fourier/sqp_tvlqr_noise0.3')]
fig, ax = plt.subplots(figsize=(3.3, 2.3))
for k, (label, color, offset) in enumerate([(r'$\sigma=1$', NOISE1, -.19), (r'$\sigma=0.3$', NOISE03, .19)]):
    stats = np.array([mean_ci(episodes(names[1+k])) for names in planners])
    x = np.arange(len(planners))+offset
    ax.bar(x, stats[:, 0], .36, color=color, label=label)
    ax.errorbar(x, stats[:, 0], [stats[:, 0]-stats[:, 1], stats[:, 2]-stats[:, 0]], fmt='none', ecolor='k',
                elinewidth=.7, capsize=1.5, capthick=.7)
    for xi, (m, low, high) in zip(x, stats):
        ax.text(xi, high+.05, f'{m:.2f}', ha='center', fontsize=6.5)
for y in (COURSE_PLANNER, COURSE_POLICY):
    ax.axhline(y, color=GRAY, lw=.7, ls='--', zorder=0)
ax.text(3.62, COURSE_PLANNER+.02, 'course planner', fontsize=6, color='0.3', va='bottom')
ax.text(3.62, COURSE_POLICY-.02, 'course policy', fontsize=6, color='0.3', va='top')
ax.set_xticks(range(len(planners)), [p[0] for p in planners])
ax.set_xlim(-.55, 3.55)
ax.set_ylim(0, 3.95)
ax.set_ylabel('Mean boxes')
ax.legend(loc='upper left', ncol=2, handlelength=1.2, columnspacing=1)
save(fig, 'planners')

# =============================================================================== compute
base, base_n = course_planner_s()
points = [  # label, timing run, result run, noise, marker, label offset in points
    ('policy alone', 'policy_only', 'policy_only', 1, 'o', (5, -3)),
    ('CEM', 'cem_fourier', 'fourier/cem', 1, 'o', (-7, 5)),
    ('SQP', 'sqp_fourier', 'fourier/sqp', 1, 'o', (-7, 5)),
    ('SQP+TVLQR', 'sqp_tvlqr_fourier', 'fourier/sqp_tvlqr', 1, 'o', (4, -9)),
    ('CEM, DINO-WM', 'cem_dinowm', 'dinowm_cls/cem', 1, 's', (-22, -10)),
    ('policy alone', 'policy_only_noise0.3', 'policy_only_noise0.3', .3, 'o', (5, -3)),
    ('CEM', 'cem_fourier_noise0.3', 'fourier/cem_noise0.3', .3, 'o', (4, -9)),
    ('SQP (submitted)', 'sqp_fourier_noise0.3', 'fourier/sqp_noise0.3', .3, 'o', (-42, 5)),
    ('SQP+TVLQR', 'sqp_tvlqr_fourier_noise0.3', 'fourier/sqp_tvlqr_noise0.3', .3, 'o', (4, -9)),
]
fig, ax = plt.subplots(figsize=(3.3, 2.3))
ax.axvspan(3, 20, color='0.93', lw=0, zorder=0)
ax.axvline(3, color=GRAY, lw=.7, ls='--')
ax.text(3.15, 1.33, '3$\\times$ limit', fontsize=6.5, color='0.3')
for label, timing, run, noise, marker, offset in points:
    x, y = agent_s(timing)/base, mean_ci(episodes(run))[0]
    ax.plot(x, y, marker=marker, ms=4.5, color=NOISE03 if noise == .3 else NOISE1, ls='', zorder=4)
    ax.annotate(label, (x, y), xytext=offset, textcoords='offset points', fontsize=6.3)
ax.plot(1, COURSE_PLANNER, marker='D', ms=4, color='k', ls='')
ax.annotate('course planner', (1, COURSE_PLANNER), xytext=(5, -3), textcoords='offset points', fontsize=6.3)
x = agent_s('sqp_dinowm')/base
ax.annotate(f'SQP on DINO-WM\n{x:.1f}$\\times$, not run', (7.2, 2.0), fontsize=6, ha='center', color='0.3')
for label, color, marker in [(r'$\sigma=1$', NOISE1, 'o'), (r'$\sigma=0.3$', NOISE03, 'o'),
                             ('DINO-WM', '0.4', 's')]:
    ax.plot([], [], marker=marker, ms=4.5, color=color, ls='', label=label)
ax.set_xscale('log')
ax.set_xlim(.3, 14)
ax.set_ylim(1.25, 3.25)
ax.set_xticks([.5, 1, 2, 3, 5, 10], ['0.5', '1', '2', '3', '5', '10'])
ax.minorticks_off()
ax.set_xlabel('Agent time relative to the course planner')
ax.set_ylabel('Mean boxes')
ax.legend(loc='lower left', bbox_to_anchor=(0, .17), handletextpad=.2)
save(fig, 'compute')
print('course planner agent_s %.1f over %d episodes' % (base, base_n))

# =============================================================================== stages
stages = [('Course\npolicy', None, 'tab:gray'),  # its published 1.27
          ('DINOv2 +\nplain FM', 'base_fm/base_policy', NOISE1),
          ('+ goal\nconditioning', 'policy_only', NOISE1),
          ('+ SQP on\nFourier WM', 'fourier/sqp', NOISE1),
          ('+ sampling\nat $\\sigma=0.3$', 'fourier/sqp_noise0.3', NOISE03)]
fig, ax = plt.subplots(figsize=(3.3, 2.3))
previous = None
for i, (label, run, color) in enumerate(stages):
    if run:
        m, low, high = mean_ci(episodes(run))
        ax.bar(i, m, .6, color=color)
        ax.errorbar(i, m, [[m-low], [high-m]], fmt='none', ecolor='k', elinewidth=.7, capsize=1.5, capthick=.7)
    else:
        m = high = COURSE_POLICY
        ax.bar(i, m, .6, color='0.75')
    ax.text(i, high+.05, f'{m:.2f}' + ('' if previous is None else f'\n(+{m-previous:.2f})'), ha='center',
            va='bottom', fontsize=6.3, linespacing=1.1, bbox=dict(fc='white', ec='none', pad=.4))
    previous = m
ax.axhline(COURSE_PLANNER, color=GRAY, lw=.7, ls='--', zorder=0)
ax.text(4.42, COURSE_PLANNER, 'course\nplanner', fontsize=6, color='0.3', va='center')
ax.set_xticks(range(len(stages)), [s[0] for s in stages], fontsize=6.5)
ax.set_xlim(-.5, 4.4)
ax.set_ylim(0, 3.8)
ax.set_ylabel('Mean boxes')
save(fig, 'stages')

# =============================================================================== prediction
prediction = json.loads((E/'prediction/val.json').read_text())
seconds = [b*.5 for b in prediction['blocks_ahead']]
fig, ax = plt.subplots(figsize=(3.3, 2.3))
for key, label, color, style in [('hold', 'no change', GRAY, '--'), ('dinowm', 'DINO-WM', DINOWM, '-'),
                                 ('fourier', 'Fourier (ours)', FOURIER, '-')]:
    ax.plot(seconds, prediction[key], color=color, ls=style, lw=1.2, marker='o', ms=3.5, label=label)
    if key != 'hold':  # the value above the upper of the two models at each horizon, below the lower
        other = prediction['dinowm' if key == 'fourier' else 'fourier']
        for s, v, w in zip(seconds, prediction[key], other):
            ax.annotate(f'{v:.2f}', (s, v), xytext=(0, 4 if v > w else -9), textcoords='offset points',
                        fontsize=6.3, ha='center')
ax.set_xscale('log', base=2)
ax.set_xticks(seconds, ['0.5 s', '2 s', '8 s'])
ax.minorticks_off()
ax.set_ylim(0, 1.15)
ax.set_xlabel('Prediction horizon')
ax.set_ylabel('Latent MSE (z-scored)')
ax.legend(loc='upper left')
save(fig, 'prediction')
