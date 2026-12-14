"""CPU tests for the goal-conditioned planner ports. No simulator or weights required."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from dinowm_baseline.transfer_planner import PolicyAgent, TransferPlanner, VARIANTS


class FakePolicy:
    cfg = SimpleNamespace(context=3, action_dim=125, horizon=16)

    def __init__(self):
        self.calls = []

    def conditioned_context(self, context, goal, remaining):
        return context + goal[:, None] + remaining[:, None, None]

    def backbone(self, context, blocks, time):
        self.calls.append((blocks.clone(), time.clone()))
        return time[..., None].expand_as(blocks) * .1


def fake_init(agent, policy_path, encoder_path, device):
    agent.device = device
    agent.generate, agent.lag, agent.n_steps = 16, 0, 10
    agent.policy = FakePolicy()
    agent.a_mean, agent.a_std = np.zeros(125, np.float32), np.ones(125, np.float32)
    agent.z_mean, agent.z_std = torch.zeros(1), torch.ones(1)
    agent.generator = torch.Generator()
    agent.encode = lambda frames: torch.as_tensor(frames, dtype=torch.float32)


class FakeFourier:
    z_mean, z_std = torch.zeros(1), torch.ones(1)

    def __init__(self):
        self.batches = []

    def terminal(self, z, native):
        self.batches.append(native.reshape(len(native), -1, 5, 25).clone())
        return native[:, -1, :1]

    def block_rollout(self, z, native):
        self.batches.append(native.clone())
        return native[:, :, 0, :1]


def build(variant, count=32):
    with patch.object(PolicyAgent, '__init__', fake_init), patch(
            'dinowm_baseline.transfer_planner.load_fourier', return_value=(FakeFourier(), {})):
        agent = TransferPlanner('.', variant, device='cpu', candidates=count)
    agent.reset([[0], [1]], seed=42)
    return agent


class TransferTests(unittest.TestCase):
    def test_budgets(self):
        for variant, count in [('continuation', 2), ('timed', 0), ('midpoint', 33), ('clean_prefix', 12),
                               ('antithetic', 3), ('antithetic_feedback', 31)]:
            with self.subTest(variant=variant), self.assertRaises(ValueError):
                build(variant, count)

    def test_determinism_and_clipping(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                agent = build(variant, 16)
                first = agent.step([.1])
                self.assertEqual(first.shape, (5, 25))
                expected = 15 if variant == 'continuation' else 16
                self.assertEqual(sum(map(len, agent.fm.batches)), expected)
                for native in agent.fm.batches:
                    self.assertLessEqual(native.abs().max().item(), 1)
                agent.reset([[0], [1]], seed=42)
                np.testing.assert_array_equal(agent.step([.1]), first)

    def test_continuation_shift_and_reuse_limit(self):
        agent = build('continuation', 3)
        # Force the last plan to win. At the first decision that is a fresh
        # proposal. The next 15 decisions should select the shifted suffix.
        def terminal(z, native):
            agent.fm.batches.append(native.reshape(len(native), -1, 5, 25).clone())
            return torch.arange(len(native) - 1, -1, -1).float()[:, None]

        agent.fm.terminal = terminal
        agent.step([.1])
        first = agent.fm.batches[0]
        self.assertEqual(first.shape, (2, 16, 5, 25))
        torch.testing.assert_close(agent.kept[:-1], first[-1, 1:])
        self.assertTrue((agent.kept[-1] == 0).all())
        for i in range(1, 16):
            action = agent.step([.1])
            self.assertEqual(agent.fm.batches[-1].shape, (3, 16 - i, 5, 25))
            np.testing.assert_array_equal(action, first[-1, i].numpy())
            self.assertEqual(agent.reused, i)
        self.assertIsNone(agent.kept)
        agent.step([.1])
        self.assertEqual(len(agent.fm.batches[-1]), 2)
        self.assertEqual(agent.reused, 0)
        agent.reset([[0], [1]], seed=42)
        self.assertIsNone(agent.kept)
        agent.step([.1])
        torch.testing.assert_close(agent.fm.batches[-1], first, atol=0, rtol=0)

    def test_continuation_invalid_score_falls_back_to_anchor(self):
        agent = build('continuation', 3)
        def terminal(z, native):
            agent.fm.batches.append(native.clone())
            return torch.tensor([[.5], [float('nan')]])
        agent.fm.terminal = terminal
        action = agent.step([.1])
        np.testing.assert_array_equal(action, agent.fm.batches[-1][0, :5].numpy())

    def test_cached_modulation_matches_original_block(self):
        from dinowm_baseline.cached_decoder import _forward_modulated
        from policy.backbone import Block
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(81)
            block = Block(dim=16, heads=4, mlp=32).eval()
            block.ada[-1].weight.normal_(std=.2)  # Exercise nonzero gains.
            x, cond = torch.randn(2, 5, 16), torch.randn(2, 5, 16)
            mask = torch.ones(5, 5, dtype=torch.bool).tril()
            out = _forward_modulated(block, x, block.ada(cond), mask)
            torch.testing.assert_close(out, block(x, cond, mask), atol=0, rtol=0)

    def test_integration_and_mirrored_noise(self):
        for variant, integral in [('timed', .055), ('midpoint', .05), ('antithetic', .055)]:
            agent = build(variant)
            result = agent._sample(torch.zeros(1, 3, 1), torch.zeros(1), 16)
            self.assertEqual(len(agent.policy.calls), 10)
            x = agent.policy.calls[0][0]
            torch.testing.assert_close(result, x - integral)
            if variant == 'antithetic':
                torch.testing.assert_close(x[:16], -x[16:])

    def test_prefixes_are_clean_and_ranked_by_group(self):
        agent = build('clean_prefix')
        # Parent zero scores best initially. Parent one has better completions.
        distances = [torch.arange(16), torch.tensor([9, 0, 6, 7]).repeat_interleave(4)]

        def prediction(z, native):
            agent.fm.batches.append(native.clone())
            return distances.pop(0).float()[:, None, None].expand(-1, native.shape[1], 1)

        agent.fm.block_rollout = prediction
        returned = agent.step([.1])
        original, completed = agent.fm.batches
        self.assertEqual((len(original), len(completed)), (16, 16))
        torch.testing.assert_close(completed[:, 0], original[:4, 0].repeat_interleave(4, dim=0))
        np.testing.assert_array_equal(returned, original[1, 0].numpy())
        for x, time in agent.policy.calls[10:]:
            self.assertTrue((time[:, 0] == 0).all())
            self.assertTrue((time[:, 1:] > 0).all())
            torch.testing.assert_close(x[:, 0], agent.policy.calls[10][0][:, 0])

    def test_one_block_deadline(self):
        agent = build('clean_prefix')
        agent.observation = 15
        agent.step([.1])
        self.assertEqual(len(agent.fm.batches), 1)
        self.assertEqual(agent.fm.batches[0].shape, (32, 1, 5, 25))
        agent.step([.2])
        self.assertEqual(agent.index, 1)
        self.assertEqual(agent.fm.batches[-1].shape, (16, 16, 5, 25))

    def test_feedback_resets(self):
        agent = build('antithetic_feedback')
        for _ in range(5):
            agent.step([.1])
        self.assertEqual(agent.errors, 4)
        self.assertIsNotNone(agent.bias)
        agent.reset([[0], [1]], seed=42)
        self.assertEqual(agent.errors, 0)
        self.assertIsNone(agent.bias)
        self.assertIsNone(agent.forecast)


if __name__ == '__main__':
    unittest.main()
