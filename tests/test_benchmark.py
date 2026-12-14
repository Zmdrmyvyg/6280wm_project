"""Test journaling using in-memory results. No course dependencies or simulations."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from planners.registry import resolve
from scripts import benchmark


class JournalTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.manifest = dict(scope='screen', scenes=[100038, 100042], sample_seeds=[0],
                             workers=1, gpus=[0], video=False, renderer='osmesa')
        self.inputs = dict(policy='a', world_model='b', goals='c')
        self.design = resolve('midpoint')

    def records(self, jobs, *args):
        for job in jobs:
            yield dict(scene_seed=job[4], sample_seed=job[-1], max_placed=2,
                       steps=10, agent_s=0.2, seconds=0.4, final_count=1)

    def execute(self):
        with redirect_stdout(StringIO()):
            benchmark.execute(self.out, self.manifest, self.inputs, self.design)

    def test_resume_journal(self):
        def interrupted(jobs, *args):
            yield next(self.records(jobs))
            raise RuntimeError('interrupted')

        with patch.object(benchmark, 'dispatch', interrupted), self.assertRaises(RuntimeError):
            self.execute()
        self.assertFalse((self.out/'report.json').exists())
        with patch.object(benchmark, 'dispatch', self.records), \
                patch.object(benchmark, 'summarize', return_value={'episodes': 2}) as summary:
            self.execute()
            self.assertEqual(len(summary.call_args.args[0]), 2)
            with patch.object(benchmark, 'dispatch', side_effect=AssertionError('repeated a completed run')):
                self.execute()
        journal = self.out/'episodes.jsonl'
        rows = [json.loads(s) for s in journal.read_text().splitlines()]
        self.assertEqual([r['scene_seed'] for r in rows], self.manifest['scenes'])
        self.assertGreaterEqual(rows[1]['active_wall_s'], rows[0]['active_wall_s'])
        with journal.open('a') as f:
            f.write(json.dumps(rows[0]) + '\n')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.execute()

    def test_configuration_guard(self):
        benchmark.read_completed(self.out, self.manifest, set())
        self.manifest['renderer'] = 'egl'
        with self.assertRaisesRegex(ValueError, 'Configuration'):
            self.execute()

    def test_incomplete_full_run(self):
        self.manifest['scope'] = 'full'
        with self.assertRaisesRegex(ValueError, '300 official scenes'):
            self.execute()

    def test_invalid_score(self):
        with self.assertRaisesRegex(ValueError, 'Invalid episode metrics'):
            benchmark.validate(dict(scene_seed=1, sample_seed=2, max_placed=5), {(1, 2)}, {})
