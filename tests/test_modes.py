"""Transmission mode constraints during bitrate selection."""
import importlib.util
import unittest
import numpy as np
from adaptive_3dgs.streaming import Catalog, BandwidthTrace, StreamingEnv, feasible_mask


def catalog(k=2, levels=3):
    sizes = np.tile(np.linspace(30000, 10000, levels), (k, 1))
    return Catalog(sizes/10, sizes, np.ones_like(sizes)*0.01,
                   np.tile(np.linspace(60, 20, levels), (k, 1)),
                   np.tile(np.linspace(1, 0.7, levels), (k, 1)), np.ones_like(sizes)*100,
                   np.ones(k), np.ones(k), np.ones(k)*0.8,
                   np.ones(k)*3, np.ones(k)*0.02, np.zeros(3))


class ModeConstraintTests(unittest.TestCase):
    def test_default_preserves_both_modes(self):
        env = StreamingEnv([catalog()], BandwidthTrace([1]))
        self.assertTrue(env.observe()["option_mask"].all())

    def test_reconstructed_only_mask_and_step_rejection(self):
        env = StreamingEnv([catalog()], BandwidthTrace([1]), allowed_modes=("reconstructed",))
        mask = env.observe()["option_mask"]
        self.assertTrue(mask[:, :3].all())
        self.assertFalse(mask[:, 3:].any())
        with self.assertRaisesRegex(ValueError, "disabled transmission"):
            env.step(np.array([0, 3]))
        self.assertEqual(env.index, 0)
        info = env.step(np.array([0, 0]))[3]
        self.assertEqual(info["encoded_fraction"], 0)
        self.assertEqual(info["encoded_s"], 0)
        self.assertEqual(info["decode_s"], 0)

    def test_future_budget_uses_enabled_options(self):
        sizes = np.array([[10, 4, 1], [10, 4, 1]], dtype=float)
        mask = np.array([[1, 1, 0], [1, 1, 0]], dtype=bool)
        np.testing.assert_array_equal(feasible_mask(sizes, 0, 11, mask), [False, True, False])
        np.testing.assert_array_equal(feasible_mask(sizes, 0, 1, mask), [False, True, False])

    def test_feasible_mask_reserves_bytes_with_one_transmission_mode(self):
        c = catalog()
        env = StreamingEnv([c], BandwidthTrace([1]), allowed_modes="reconstructed")
        mask = env.observe()["option_mask"]
        for budget, expected in ((100, [2]), (20000, [2]), (30000, [1, 2]), (40000, [0, 1, 2])):
            enabled = feasible_mask(c.option_sizes, 0, budget, mask)
            np.testing.assert_array_equal(np.flatnonzero(enabled), expected)

    def test_invalid_modes_and_empty_option_row_rejected(self):
        for modes in ((), ("unknown",)):
            with self.assertRaises(ValueError):
                StreamingEnv([catalog()], BandwidthTrace([1]), allowed_modes=modes)
        with self.assertRaises(ValueError):
            feasible_mask(np.ones((2, 3)), 0, 5, np.array([[1, 0, 0], [0, 0, 0]], bool))


HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "Install .[train] for policy action tests")
class PolicyModeConstraintTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(2)
        torch.manual_seed(123)

    def test_policy_reconstructed_only_including_impossible_budget(self):
        import torch
        from adaptive_3dgs.meta import select_actions
        for bandwidth in (1.0, 0.0001):
            env = StreamingEnv([catalog()], BandwidthTrace([bandwidth]), allowed_modes="reconstructed")
            obs = env.observe()
            # Stress the mask with large logits for disabled actions.
            logits = torch.tensor([[-1e10, -1e10, -1e10, 1e10, 1e10, 1e10]]).repeat(2, 1)
            for deterministic in (False, True):
                actions, masks = select_actions(logits, obs, deterministic=deterministic)
                self.assertTrue((actions < 3).all())
                self.assertFalse(masks[:, 3:].any())
            info = env.step(actions)[3]
            if bandwidth < 0.001:
                self.assertFalse(info["budget_feasible"])
                np.testing.assert_array_equal(actions, [2, 2])

    def test_invisible_tiles_respect_encoded_only(self):
        import torch
        from adaptive_3dgs.meta import select_actions
        c = catalog()
        c.visibility[:] = 0
        env = StreamingEnv([c], BandwidthTrace([0]), allowed_modes="encoded")
        actions, _ = select_actions(torch.randn(2, 6), env.observe())
        np.testing.assert_array_equal(actions, [3, 3])
        info = env.step(actions)[3]
        self.assertEqual(info["bytes"], 0)
        self.assertTrue(info["budget_feasible"])

    def test_legacy_observation_without_mask_still_works(self):
        import torch
        from adaptive_3dgs.meta import select_actions
        env = StreamingEnv([catalog()], BandwidthTrace([1]))
        obs = env.observe()
        del obs["option_mask"]
        actions, masks = select_actions(torch.randn(2, 6), obs)
        self.assertEqual(actions.shape, (2,))
        self.assertEqual(tuple(masks.shape), (2, 6))

    def test_mode_restricted_maml_keeps_finite_gradients(self):
        import torch
        from adaptive_3dgs.meta import FiLMPolicy, meta_train
        policy = FiLMPolicy(levels=3, hidden=12)
        def factory(episode):
            return StreamingEnv([catalog(), catalog(3)], BandwidthTrace([1]), allowed_modes="reconstructed")
        logs = meta_train(policy, [factory], iterations=1)
        self.assertTrue(np.isfinite(logs[0]["loss"]))
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in policy.parameters()))


if __name__ == "__main__":
    unittest.main()
