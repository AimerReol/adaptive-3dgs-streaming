import importlib.util
import tempfile
import unittest
import numpy as np
from test_core import catalog, static_frame

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "Install .[train] for neural tests")
class LearningTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(2)
        torch.manual_seed(12)

    def test_saliency_backward_and_variable_cardinality(self):
        import torch
        from adaptive_3dgs.models import SaliencyNet
        model = SaliencyNet(channels=8, k=3, levels=2)
        current, previous = torch.randn(2, 12, 6), torch.randn(2, 9, 6)
        labels = torch.tensor([0.2, 0.8])
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        losses = []
        for _ in range(16):
            loss = torch.nn.functional.smooth_l1_loss(model(current, previous), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        self.assertLess(losses[-1], losses[0])
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertEqual(model(torch.randn(1, 1, 6), torch.randn(1, 1, 6)).shape, (1,))

    def test_hash_deformation_fits_translation(self):
        import torch
        from adaptive_3dgs.models import DeformationField, fit_deformation
        xyz = torch.rand(20, 3)
        q = torch.tensor([[1., 0, 0, 0]]).expand(20, -1)
        field = DeformationField([0, 0, 0], [1, 1, 1], levels=2, table_size=32, hidden=16)
        initial, initial_q = field(xyz, q)
        torch.testing.assert_close(initial, xyz)
        losses = fit_deformation(field, xyz, q, xyz+0.05, q, steps=40, lr=0.01)
        self.assertLess(losses[-1], losses[0]*0.15)
        _, rotations = field(xyz, q)
        torch.testing.assert_close(rotations.norm(dim=-1), torch.ones(20))

    def test_neural_bundle_roundtrip(self):
        from adaptive_3dgs.codec import (train_neural_bundle, decode_neural_bundle,
                                         pack_field_tile, unpack_field_tile)
        scene = static_frame()
        rows = [np.arange(6), np.arange(6, 12)]
        with tempfile.TemporaryDirectory() as directory:
            metadata = train_neural_bundle(scene, [scene], rows, [[0, 1]], directory,
                                           steps=2, levels=2, table_size=32, hidden=16)
            frames = decode_neural_bundle(directory)
            payload = pack_field_tile(scene.subset(rows[0]), directory, metadata, 0)
            tile_frames = unpack_field_tile(payload)
        self.assertEqual(len(frames), 2)
        self.assertEqual(len(tile_frames), len(frames))
        for frame, tile in zip(frames, tile_frames):
            np.testing.assert_allclose(tile.xyz, frame.xyz[rows[0]], atol=1e-6)
            np.testing.assert_array_equal(tile.ids, scene.ids[rows[0]])

    def test_meta_support_query_updates_and_second_order_gradient(self):
        import torch
        from adaptive_3dgs.meta import FiLMPolicy, meta_train, adapt, rollout, policy_loss
        from adaptive_3dgs.streaming import StreamingEnv, BandwidthTrace
        policy = FiLMPolicy(hidden=12)
        calls = []
        def factory(episode):
            calls.append(episode)
            return StreamingEnv([catalog(2), catalog(3)], BandwidthTrace([0.2+0.02*episode, 0.5]))
        before = {name: p.detach().clone() for name, p in policy.named_parameters()}
        logs = meta_train(policy, [factory], iterations=2)
        self.assertEqual(calls, [0, 1, 2, 3])
        self.assertTrue(all(np.isfinite(row["loss"]) for row in logs))
        self.assertGreater(sum((before[name]-p).norm().item() for name, p in policy.named_parameters()), 0)
        # Adapted weights retain a path to initial policy parameters.
        params = adapt(policy, factory, first_order=False)
        query = rollout(policy, params, factory(8))
        loss = policy_loss(policy, params, query)
        gradients = torch.autograd.grad(loss, tuple(policy.parameters()))
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
        self.assertGreater(sum(g.norm().item() for g in gradients), 0)

    def test_weight_head_affects_adapted_actor_through_meta_gradient(self):
        import torch
        from adaptive_3dgs.meta import FiLMPolicy, adapt
        from adaptive_3dgs.streaming import StreamingEnv, BandwidthTrace
        policy = FiLMPolicy(hidden=12)
        def factory(_):
            return StreamingEnv([catalog(2)], BandwidthTrace([10]))
        adapted = adapt(policy, factory, first_order=False)
        # Isolate the gradient through the support update.
        grad, = torch.autograd.grad(adapted["actor.2.bias"][0], policy.weight_head[-1].bias)
        self.assertGreater(grad.abs().sum().item(), 0.)

    def test_action_mask_enforces_budget_and_infeasibility_is_reported(self):
        import torch
        from adaptive_3dgs.meta import select_actions
        from adaptive_3dgs.streaming import StreamingEnv, BandwidthTrace
        env = StreamingEnv([catalog(3)], BandwidthTrace([0.2]))
        obs = env.observe()
        actions, masks = select_actions(torch.randn(3, 10), obs)
        self.assertLessEqual(obs["sizes"][np.arange(3), actions].sum(), obs["budget"])
        env = StreamingEnv([catalog(3)], BandwidthTrace([0.0001]))
        obs = env.observe()
        actions, _ = select_actions(torch.randn(3, 10), obs)
        self.assertFalse(env.step(actions)[3]["budget_feasible"])


if __name__ == "__main__":
    unittest.main()
