import tempfile
import unittest
from pathlib import Path
import numpy as np
from adaptive_3dgs.scene import Gaussians, quaternion_multiply
from adaptive_3dgs.tiling import (weighted_order, quality_levels, uniform_tiles, adaptive_merge,
                                  adjacent, boundary_blend, saliency_blend, saliency_labels, motion_groups)
from adaptive_3dgs.codec import pack_reconstructed, unpack_reconstructed
from adaptive_3dgs.render import Camera, render, psnr, ssim
from adaptive_3dgs.streaming import (Catalog, BandwidthTrace, StreamingEnv, QoEConfig,
                                     quality_terms, reward_components, feasible_mask)


def static_frame():
    """Fixed test points covering a 4 by 3 grid."""
    xyz = [[x, y, 3] for x in (-.6, -.2, .2, .6) for y in (-.4, 0, .4)]
    return Gaussians(xyz, np.tile([.05, .07, .06], (12, 1)),
                     np.tile([1., .3, .2, .1], (12, 1)), np.linspace(.4, .9, 12),
                     np.zeros((12, 1, 3)), np.arange(100, 112))


def catalog(k=2, levels=5):
    encoded = np.tile(np.linspace(10000, 5000, levels), (k, 1))
    return Catalog(encoded, encoded*3, np.full_like(encoded, 0.02),
                   np.tile(np.linspace(60, 20, levels), (k, 1)),
                   np.tile(np.linspace(1, 0.7, levels), (k, 1)), np.ones_like(encoded)*100,
                   np.linspace(0, 1, k), np.ones(k), np.ones(k)*0.8,
                   np.ones(k)*3, np.ones(k)*0.02, np.zeros(3))


class GaussianTests(unittest.TestCase):
    def test_rotation_volume_and_opacity_weight(self):
        s = static_frame()
        expected = s.opacity*np.sqrt(np.linalg.det(s.covariance))
        np.testing.assert_allclose(s.weights, expected, rtol=2e-5)

    def test_quaternion_composition_identity(self):
        q = static_frame().rotations
        np.testing.assert_allclose(quaternion_multiply(q, np.array([1, 0, 0, 0])), q)

    def test_npz_roundtrip_preserves_ids(self):
        s = static_frame().subset([2, 5, 9])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"scene.npz"
            s.save(path)
            restored = Gaussians.load(path)
        np.testing.assert_allclose(s.xyz, restored.xyz)
        np.testing.assert_array_equal(s.ids, restored.ids)

    def test_ascii_graphdeco_ply_activation(self):
        names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
                 "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"scene.ply"
            path.write_text("ply\nformat ascii 1.0\nelement vertex 1\n"+
                            "".join(f"property float {name}\n" for name in names)+
                            "end_header\n0 0 3 0 0 0 0 -2 -2 -2 1 0 0 0\n", encoding="ascii")
            s = Gaussians.load(path)
        self.assertAlmostEqual(float(s.opacity[0]), 0.5)
        np.testing.assert_allclose(s.scales, np.exp(-2))
        np.testing.assert_allclose(s.rgb, 0.5)

    def test_binary_ply_preserves_higher_sh(self):
        names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"]+[f"f_rest_{i}" for i in range(9)]+[
            "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
        values = np.zeros(len(names), dtype="<f4")
        values[2], values[-4] = 3, 1
        values[6:15] = np.arange(9)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"scene.ply"
            header = "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"+"".join(f"property float {name}\n" for name in names)+"end_header\n"
            path.write_bytes(header.encode()+values.tobytes())
            s = Gaussians.load(path)
        self.assertEqual(s.sh.shape, (1, 4, 3))
        np.testing.assert_array_equal(s.sh[0, 1:], np.arange(9).reshape(3, 3).T)


class TilingTests(unittest.TestCase):
    def test_sampling_zero_weights_and_reproducibility(self):
        a = weighted_order([0, 1, 0, 3], np.random.default_rng(1))
        b = weighted_order([0, 1, 0, 3], np.random.default_rng(1))
        np.testing.assert_array_equal(a, b)
        self.assertEqual(set(a[:2]), {1, 3})
        self.assertEqual(set(weighted_order([0, 0, 0], np.random.default_rng(2))), {0, 1, 2})

    def test_pruning_nested_bounds_and_salience(self):
        a = quality_levels(np.ones(1000), 0, np.random.default_rng(7))
        b = quality_levels(np.ones(1000), 1, np.random.default_rng(7))
        self.assertGreaterEqual(len(a[-1]), 500)
        self.assertGreater(len(b[-1]), len(a[-1]))
        for high, low in zip(a, a[1:]):
            self.assertTrue(set(low).issubset(high))
        self.assertGreaterEqual(len(quality_levels([1], 0, np.random.default_rng(1))[-1]), 1)

    def test_tiling_no_duplicates_and_connected_merges(self):
        scene = static_frame()
        fine = uniform_tiles(scene, (4, 3, 1))
        for t in fine:
            t.saliency = t.id/len(fine)
        merged = adaptive_merge(fine, 4)
        np.testing.assert_array_equal(np.sort(np.concatenate([t.indices for t in merged])), np.arange(len(scene)))
        for tile in merged:
            reached = {next(iter(tile.cells))}
            while True:
                extra = {cell for cell in tile.cells if any(sum(abs(a-b) for a, b in zip(cell, old)) == 1 for old in reached)}
                if extra.issubset(reached):
                    break
                reached |= extra
            self.assertEqual(reached, tile.cells)

    def test_labels_and_blend(self):
        coverage = np.zeros((2, 3, 3))
        coverage[:, :, 1] = 1
        np.testing.assert_allclose(saliency_labels(coverage), [0, 1, 0], atol=1e-9)
        np.testing.assert_allclose(saliency_labels(np.ones_like(coverage)), 0)
        self.assertAlmostEqual(float(boundary_blend(0, 1, 0)), 0.5)
        np.testing.assert_allclose(saliency_blend(np.zeros((2, 3)), np.ones((2, 3)), [0, 1]),
                                   [[0, 0, 0], [1, 1, 1]])

    def test_static_motion_has_no_fields(self):
        scene = static_frame()
        tiles = uniform_tiles(scene, (2, 2, 1))
        for i, tile in enumerate(tiles):
            tile.saliency = i/len(tiles)
        classes, groups, motion = motion_groups(tiles, tiles, scene, scene)
        self.assertTrue(np.all(classes == "static"))
        self.assertEqual(groups, [])
        np.testing.assert_allclose(motion, 0)


class CodecRenderTests(unittest.TestCase):
    def test_reconstructed_payload_preserves_attributes(self):
        frame = static_frame()
        restored, = unpack_reconstructed(pack_reconstructed([frame]))
        for field in ("xyz", "rotations", "scales", "opacity", "sh", "ids"):
            np.testing.assert_allclose(getattr(frame, field), getattr(restored, field))

    def test_renderer_and_metrics(self):
        scene = static_frame()
        a = render(scene, Camera(width=32, height=32, focal=28))
        b = render(scene.subset([0]), Camera(width=32, height=32, focal=28))
        self.assertTrue(np.isfinite(a).all())
        self.assertGreater(a.std(), 0.01)
        self.assertAlmostEqual(ssim(a, a), 1)
        self.assertLess(ssim(a, b), 1)
        self.assertEqual(psnr(a, a), 60)


class StreamingTests(unittest.TestCase):
    def test_network_outage_integrates_wall_time(self):
        trace = BandwidthTrace([8, 0, 8])
        self.assertAlmostEqual(trace.download(1_500_000, 0), 2.5)
        self.assertAlmostEqual(trace.download(500_000, 1), 1.5)
        self.assertEqual(trace.download(0, 1), 0)
        with self.assertRaises(RuntimeError):
            BandwidthTrace([0, 0]).download(1, 0)

    def test_pipeline_and_buffer_equations(self):
        c = catalog(levels=1)
        c.encoded_bytes[:] = 1e6
        c.reconstructed_bytes[:] = 4e6
        c.decode_seconds[:] = 4
        env = StreamingEnv([c], BandwidthTrace([8]), parallel_decode=2)
        _, reward, done, info = env.step(np.array([1, 0]))
        self.assertAlmostEqual(info["latency_s"], 5)
        self.assertAlmostEqual(info["stall_s"], 4)
        self.assertAlmostEqual(info["buffer_s"], 1)
        self.assertTrue(done)
        paper = StreamingEnv([c], BandwidthTrace([8]), parallel_decode=2, buffer_model="paper")
        self.assertAlmostEqual(paper.step(np.array([1, 0]))[3]["stall_s"], 3)

    def test_buffer_limit_adds_wait(self):
        c = catalog()
        c.encoded_bytes[:] = 1
        c.decode_seconds[:] = 0
        env = StreamingEnv([c]*8, BandwidthTrace([1000]), max_buffer=5)
        rows = [env.step(np.array([5, 5]))[3] for _ in range(8)]
        self.assertTrue(all(row["buffer_s"] <= 5+1e-8 for row in rows))
        self.assertGreater(sum(row["wait_s"] for row in rows), 2)

    def test_invisible_tiles_cost_and_quality_zero(self):
        c = catalog()
        c.visibility[:] = 0
        env = StreamingEnv([c], BandwidthTrace([0]))
        info = env.step(np.array([0, 9]))[3]
        self.assertEqual(info["bytes"], 0)
        self.assertEqual(info["q_geo"], 0)
        self.assertEqual(info["q_render"], 0)

    def test_qoe_literal_formula_and_scalar_norm(self):
        config = QoEConfig(normalization="paper")
        g, r = quality_terms(np.array([30]), 0.8, np.array([0]), np.array([1]), np.array([0.5]), np.array([1]), config)
        self.assertAlmostEqual(g, 15)
        self.assertAlmostEqual(r, 0.8*0.5*0.5*np.exp(-1))
        components = reward_components(4, 2, 3, (1, 1), config)
        self.assertAlmostEqual(float(components[-1]), -2)

    def test_budget_mask_reserves_later_tiles(self):
        sizes = np.array([[10, 4], [10, 4]])
        np.testing.assert_array_equal(feasible_mask(sizes, 0, 8), [False, True])
        c = catalog()
        mask = feasible_mask(c.option_sizes, 0, 15000)
        self.assertTrue(mask.any())
        for action in np.flatnonzero(mask):
            remaining = 15000-c.option_sizes[0, action]
            options = feasible_mask(c.option_sizes, 1, remaining)
            self.assertTrue(options.any())
            self.assertTrue((c.option_sizes[1, options] <= remaining).all())

    def test_invalid_action_rejected(self):
        env = StreamingEnv([catalog()], BandwidthTrace([1]))
        with self.assertRaises(ValueError):
            env.step(np.array([-1, 0]))
        with self.assertRaises(ValueError):
            env.step(np.array([1.5, 2]))


if __name__ == "__main__":
    unittest.main()
