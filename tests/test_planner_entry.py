"""Check routing, original CLI isolation, and private output paths without simulation."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dinowm_baseline.transfer_config import VARIANTS
from scripts import evaluate, evaluate_transfer


class PlannerEntry(unittest.TestCase):
    def forward(self, name, *extra):
        with patch.object(evaluate_transfer, "run") as run:
            evaluate.main(["--planner", name, "--out", "runs/test", *extra])
            run.assert_called_once()
            args, cfg = run.call_args.args
            self.assertEqual(cfg["goals"], "checkpoints/goals.npz")
            return args

    def test_goal_ports(self):
        for name in VARIANTS:
            with self.subTest(name=name):
                args = self.forward(name)
                self.assertEqual(args.planner, name)
                self.assertEqual(args.num_candidate, 32)
                self.assertEqual(args.noise, 0.3)
                self.assertEqual(args.out, Path("runs/test"))

    def test_overrides(self):
        args = self.forward("clean_prefix", "--num-candidate", "16", "--noise", "1",
                            "--device", "cpu", "--shards", "4", "--shard-index", "2")
        self.assertEqual((args.num_candidate, args.noise, args.device), (16, 1, "cpu"))
        self.assertEqual((args.shards, args.shard_index), (4, 2))

    def test_original_commands_never_select_a_transfer(self):
        class OriginalPath(Exception):
            pass

        with patch.object(evaluate_transfer, "run") as transfer, \
             patch("scripts.verify_assets.verify", side_effect=OriginalPath) as original:
            for name in ("policy_only", "cem", "sqp", "sqp_tvlqr", None):
                with self.subTest(name=name), self.assertRaises(OriginalPath):
                    argv = ["--out", "runs/test", "--shards", "4", "--shard-index", "1"]
                    evaluate.main(argv + (["--planner", name] if name else []))
            self.assertEqual(original.call_count, 5)
            transfer.assert_not_called()

    def test_invalid_budgets(self):
        for planner, n in (("midpoint", "33"), ("clean_prefix", "12"), ("antithetic", "31"),
                           ("continuation", "33"), ("sqp", "8")):
            with self.subTest(planner=planner), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    self.forward(planner, "--num_candidate", n)
                self.assertEqual(ctx.exception.code, 2)

    def test_transfer_cannot_resume_or_modify_original_rank_output(self):
        import numpy as np
        from assignment.training.planning import evaluate as course

        calls = []
        def record(job):
            calls.append((job[4], job[-1]))
            return dict(scene_seed=job[4], agent_s=1., max_placed=0, success=False)

        original = course.make_agent
        with tempfile.TemporaryDirectory() as directory, \
             patch("torch.set_num_threads"), patch.object(course, "run_episode", record), \
             patch.object(evaluate_transfer, "verify_transfer_assets", return_value="fixture"), \
             patch.dict(sys.modules, {"dinowm_baseline.transfer_planner":
                                      SimpleNamespace(TransferPlanner=lambda *a, **k: object())}), \
             contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            goals = root / "goals.npz"
            np.savez(goals, seeds=np.arange(300))
            args = self.forward("continuation", "--shards", "900", "--shard-index", "0")
            args.out = root
            cfg = dict(evaluate_transfer.load_config("evaluation"), goals=str(goals))
            old = root / "rank31+1_noise0.3/seed0/scene0.json"
            old.parent.mkdir(parents=True)
            old.write_text("original")
            for _ in range(2):
                evaluate_transfer.run(args, cfg)
                self.assertIs(course.make_agent, original)
            self.assertEqual(calls, [(0, 0)])
            self.assertEqual(old.read_text(), "original")
            files = list((root / "goal_transfers").rglob("*.json"))
            self.assertEqual(len(files), 1)
            self.assertEqual(json.loads(files[0].read_text())["variant"], "continuation_n32_noise0.3")


if __name__ == "__main__":
    unittest.main()
