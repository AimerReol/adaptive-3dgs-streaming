import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_3dgs.cli import main
from adaptive_3dgs.pipeline import load_sequence
from test_core import static_frame


class SequenceInputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_encode_requires_directory_before_creating_output(self):
        output = self.root/"out"
        with patch("sys.argv", ["adaptive_3dgs", "encode", "--output", str(output)]):
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors), self.assertRaises(SystemExit) as exc:
                main()
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("--sequence", errors.getvalue())
        self.assertFalse(output.exists())

    def test_empty_directory_and_incomplete_gof(self):
        with self.assertRaisesRegex(ValueError, "No frame"):
            load_sequence(self.root, 2)
        static_frame().save(self.root/"frame_000.npz")
        with self.assertRaisesRegex(ValueError, "multiple"):
            load_sequence(self.root, 2)

    def test_loads_numeric_order_and_preserves_input(self):
        first, second = static_frame(), static_frame()
        second.opacity[:] = .25
        second.save(self.root/"frame_10.npz")
        first.save(self.root/"frame_9.npz")
        a, b = load_sequence(self.root, 2)
        np.testing.assert_array_equal(a.opacity, first.opacity)
        np.testing.assert_array_equal(b.opacity, second.opacity)
        np.testing.assert_array_equal(b.ids, second.ids)

    def test_frame_gap_rejected(self):
        for i in (0, 2):
            static_frame().save(self.root/f"frame_{i:03d}.npz")
        with self.assertRaisesRegex(ValueError, "consecutive"):
            load_sequence(self.root, 2)

    def test_sequence_requires_explicit_ids(self):
        frame = static_frame()
        frame.save(self.root/"frame_000.npz")
        np.savez(self.root/"frame_001.npz", **{k: v for k, v in vars(frame).items() if k != "ids"})
        with self.assertRaisesRegex(ValueError, "explicit Gaussian IDs"):
            load_sequence(self.root, 2)

    def test_reordered_rows_rejected(self):
        frame = static_frame()
        frame.save(self.root/"frame_000.npz")
        frame.subset(slice(None, None, -1)).save(self.root/"frame_001.npz")
        with self.assertRaisesRegex(ValueError, "row order"):
            load_sequence(self.root, 2)
