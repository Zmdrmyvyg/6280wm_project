"""Test the root planner switch. No episodes or model loads."""
import contextlib
import io
import unittest
from unittest.mock import patch

from dinowm_baseline.transfer_config import VARIANTS
from scripts import evaluate


class PlannerEntry(unittest.TestCase):
    def forward(self, name, *extra):
        with patch("dinowm_baseline.evaluate_pipeline.main") as run:
            evaluate.main(["--planner", name, "--out", "runs/test", *extra])
            run.assert_called_once()
            argv, = run.call_args.args
        return dict(zip(argv[::2], argv[1::2], strict=True))

    def test_goal_ports(self):
        for name in VARIANTS:
            with self.subTest(name=name):
                args = self.forward(name)
                self.assertEqual(args["--planner"], name)
                self.assertEqual(args["--num_candidate"], "32")
                self.assertEqual(args["--noise"], "0.3")
                self.assertEqual(args["--out"], "runs/test")
                self.assertTrue(args["--goals"].endswith("/checkpoints/goals.npz"))

    def test_overrides(self):
        args = self.forward("clean_prefix", "--num-candidate", "16", "--noise", "1",
                            "--device", "cpu", "--shards", "4", "--shard-index", "2")
        self.assertEqual(args["--num_candidate"], "16")
        self.assertEqual(float(args["--noise"]), 1.0)
        self.assertEqual(args["--device"], "cpu")
        self.assertEqual((args["--shards"], args["--shard-index"]), ("4", "2"))

    def test_retained_plan_counts_toward_total(self):
        args = self.forward("continuation", "--num_candidate", "32")
        self.assertEqual(args["--planner"], "rank31+1")
        self.assertNotIn("--num_candidate", args)

    def test_invalid_budgets(self):
        for planner, n in (("midpoint", "33"), ("clean_prefix", "12"), ("antithetic", "31"),
                           ("continuation", "33"), ("sqp", "8")):
            with self.subTest(planner=planner), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    self.forward(planner, "--num_candidate", n)
                self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
