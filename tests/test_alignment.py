"""Regression tests for streaming metrics, motion groups and viewport delivery."""
from dataclasses import replace
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from adaptive_3dgs.catalog import save_catalogs, load_catalogs
from test_core import static_frame
from adaptive_3dgs.pipeline import quality_callback
from adaptive_3dgs.render import Camera
from adaptive_3dgs.streaming import Catalog, StreamingEnv, RealEnv, BandwidthTrace, QoEConfig
from adaptive_3dgs.tiling import uniform_tiles, boundary_blend, motion_groups
from adaptive_3dgs.viewport import correct_viewport, blended_contributions


def example():
    a = np.array([[10, 5], [12, 8]])
    return Catalog(a, 2*a, a*0.001, a*3, a/12, a, [0, 1], [1, .5], [.5, 1],
                   [1, 2], [0, .1], np.zeros(3))


def neighboring_tiles():
    key = static_frame().subset([0, 1, 2, 3])
    key.xyz[:] = [[-.2, 0, 3], [-.001, 0, 3], [.2, 0, 3], [.4, 0, 3]]
    tiles = uniform_tiles(key, (2, 1, 1), (np.array([-1, -1, 2]), np.array([1, 1, 4])))
    tiles[0].saliency, tiles[1].saliency = .2, .8
    return key, tiles


class FormulaTests(unittest.TestCase):
    def test_quality_and_training_reward(self):
        c = example()
        config = QoEConfig(normalization="paper", smoothness=3)
        env = StreamingEnv([c, replace(c, smoothness_fraction=1)], BandwidthTrace([1]), config)
        _, reward, _, first = env.step([0, 0])
        self.assertAlmostEqual(first["q_geo"], 30*.5 + 36*.5/(1+np.exp(-1)))
        self.assertAlmostEqual(first["qoe"], reward)
        _, reward, _, second = env.step([1, 1])
        self.assertAlmostEqual(second["qoe"]-reward, 3*(first["q_geo"]-second["q_geo"]))
        self.assertEqual(second["stall_event"], 0)

    def test_history_roundtrip_and_shorter_rerun(self):
        history = np.arange(15).reshape(5, 3)
        c = replace(example(), viewport_history=history, viewport=history[-1], smoothness_fraction=.9)
        with TemporaryDirectory() as directory:
            save_catalogs([c, c], directory)
            save_catalogs([c], directory)
            loaded, = load_catalogs(directory)
        self.assertEqual(loaded.smoothness_fraction, .9)
        obs = StreamingEnv([loaded], BandwidthTrace([1])).observe()
        np.testing.assert_array_equal(obs["global"][:15], history.ravel())
        with self.assertRaises(ValueError):
            replace(c, viewport_history=history[::-1])

    def test_zero_initial_bandwidth(self):
        env = StreamingEnv([example()], BandwidthTrace([0, 1]))
        self.assertEqual(env.observe()["budget"], 0.)
        _, _, _, info = env.step([2, 2])
        self.assertFalse(info["budget_feasible"])
        self.assertGreater(info["encoded_s"], 1)

    def test_real_scaling_does_not_change_budget(self):
        base, real = [cls([example()], BandwidthTrace([20])) for cls in (StreamingEnv, RealEnv)]
        base.bandwidth_history = real.bandwidth_history = [30, 60]
        a, b = base.observe(), real.observe()
        self.assertAlmostEqual(b["global"][17], a["global"][17]/900)
        self.assertEqual(a["budget"], b["budget"])
        np.testing.assert_array_equal(a["sizes"], b["sizes"])
        np.testing.assert_allclose(a["tiles"][:, 10:], b["tiles"][:, 10:])

    def test_motion_groups_shared_static_and_independent(self):
        scene, tiles = neighboring_tiles()
        for dy, expected, groups in [(0, "static", []), (.02, "low", [[0, 1]]),
                                     (.1, "high", [[0], [1]])]:
            other = replace(scene, xyz=scene.xyz + [0, dy, 0])
            kinds, result, _ = motion_groups(tiles, tiles, scene, other)
            self.assertEqual(kinds.tolist(), [expected]*2)
            self.assertEqual(result, groups)

    def test_blending_preserves_membership(self):
        scene, tiles = neighboring_tiles()
        tiers = [[t.indices, t.indices[:1]] for t in tiles]
        def weights(levels, visible=(True, True)):
            return blended_contributions(scene, tiles, tiers, levels, visible)
        np.testing.assert_array_equal(weights([0, 0]), np.ones(4))
        np.testing.assert_array_equal(weights([0, 1], [True, False]), [1, 1, 0, 0])
        w = weights([0, 1])
        self.assertAlmostEqual(w[1], boundary_blend(.2, 1., -.001), places=6)
        np.testing.assert_array_equal(w[[0, 2, 3]], [1, 1, 0])

    def test_fov_correction_counts_offscreen_transfers(self):
        scene, tiles = neighboring_tiles()
        predicted = [True, False]
        corrected = correct_viewport(tiles, predicted, [20, 16], budget=20)
        np.testing.assert_array_equal(corrected, [False, True])
        np.testing.assert_array_equal(correct_viewport(tiles, predicted, [20, 24]), predicted)
        c = replace(example(), visibility=[0, 1])
        ref = scene.subset(tiles[1].indices)
        variants = [[[scene.subset(t.indices)]]*5 for t in tiles]
        c.render_delivery = quality_callback([ref], variants, [None, None], Camera(32, 32, 25),
                                             c.visibility > 0, False)
        def replay(mask):
            return StreamingEnv([c], BandwidthTrace([1])).step([0, 1], delivery_mask=mask)[3]
        bad, good = replay(predicted), replay(corrected)
        self.assertEqual((bad["bytes"], good["bytes"]), (20, 16))
        self.assertEqual((bad["missing_tiles"], good["missing_tiles"]), (1, 0))
        self.assertAlmostEqual(good["ssim"], 1)
        self.assertLess(bad["ssim"], good["ssim"])
        self.assertEqual(bad["q_geo"], 0)
        self.assertGreater(good["qoe"], bad["qoe"])
