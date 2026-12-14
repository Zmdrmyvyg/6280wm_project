"""Standard library tests for planner selection, archived presets and CLI limits."""
import contextlib
import csv
import io
import json
from pathlib import Path
import unittest

from planners.registry import catalog, resolve
from scripts.evaluate import main
from scripts.catalog import markdown

ROOT = Path(__file__).resolve().parents[1]


def preview(*args):
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        main(['--dry-run', *args])
    return json.loads(stream.getvalue())


class CatalogTests(unittest.TestCase):
    def test_index_is_current(self):
        self.assertEqual((ROOT / "PLANNERS.md").read_text(), markdown())

    def test_catalog_references(self):
        for name, entry in catalog().items():
            with self.subTest(name=name):
                default = resolve(name, allow_stereo=True)
                self.assertLessEqual(default.max_candidates, 32)
                self.assertTrue(entry['description'])
                if default.family != 'course':
                    self.assertTrue((ROOT/'planners'/default.family/f'{default.module}.py').is_file())

    def test_all_quality_run_presets(self):
        with (ROOT/'results/frozen/runs.csv').open() as f:
            for row in csv.DictReader(f):
                if not row['planner']:
                    self.assertEqual(row['group'], 'diagnostic')
                    continue
                with self.subTest(run=row['run']):
                    design = resolve(row['planner'], allow_stereo=True)
                    config = json.loads(row['config'])
                    config.setdefault('candidates', 16)
                    self.assertEqual(design.config, config)
                    self.assertEqual(f'{design.module}:{design.agent}', row['original_planner'])
        with (ROOT/'results/continuation/runs.csv').open() as f:
            for row in csv.DictReader(f):
                with self.subTest(run=row['run']):
                    name = row['planner']
                    design = resolve(name, int(row['fresh_candidates']), historical=name != 'goal')
                    config = json.loads(row['config'])
                    for k, v in design.config.items():
                        if k in config:
                            self.assertEqual(v, config[k])

    def test_budget_sharing(self):
        for name in ('midpoint', 'timed', 'antithetic', 'antithetic_feedback', 'clean_prefix'):
            for n in range(2, 33):
                design = resolve(name, n)
                self.assertEqual(design.max_candidates, n)
                self.assertEqual(design.config['candidates'], n)
                initial = design.config.get('initial_candidates', n)
                if name == 'clean_prefix':
                    self.assertEqual(initial, (n + 1) // 2)
                    self.assertEqual((n - initial) % design.config['prefix_parents'], 0)
                else:
                    self.assertEqual(initial, n)
        for name, expected in [('continuation', 31), ('bank_continuation', 28), ('refinement', 24)]:
            self.assertEqual(resolve(name, 32).config['candidates'], expected)
        for n in (16, 32, 64, 128):
            self.assertEqual(resolve('continuation', n, historical=True).max_candidates, n+1)

    def test_invalid_configuration(self):
        for name, n in [('timed', 33), ('policy_only', 2), ('clean_prefix', 1),
                        ('midpoint_graph', 16), ('low_rank_cem', 12), ('continuation', 128),
                        ('unknown', 16), ('grasp_memory', 8), ('antithetic', -1)]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                resolve(name, n)
        with self.assertRaises(ValueError):
            resolve('midpoint', 128, historical=True)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(['--dry-run', '--planner', 'goal', '--policy-seeds', '2'])

    def test_separate_directories(self):
        base = ['--planner', 'antithetic', '--out', 'test']
        full = preview(*base)
        self.assertEqual(full['episodes'], 900)
        self.assertEqual(full['policy_seeds'], [0, 2, 3])
        other = preview(*base, '--num_candidate', '16')
        screened = preview(*base, '--screen', '8', '--policy-seeds', '0', '2')
        official = preview(*base, '--official')
        self.assertEqual(official['runner'], 'course.main')
        self.assertEqual(official['episodes'], 900)
        self.assertNotEqual(official['output'], full['output'])
        self.assertEqual(screened['episodes'], 16)
        self.assertEqual(len({r['output'] for r in (full, other, screened)}), 3)
