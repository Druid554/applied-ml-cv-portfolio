from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

import cv_demo  # noqa: E402


class ComputerVisionDemoTests(unittest.TestCase):
    def test_generated_scenes_are_deterministic(self):
        first = cv_demo.make_colour_scene()
        second = cv_demo.make_colour_scene()
        self.assertTrue(np.array_equal(first, second))
        self.assertEqual(first.shape, (280, 420, 3))

    def test_kmeans_preserves_image_shape(self):
        image = cv_demo.make_colour_scene(120, 180)
        segmented = cv_demo.kmeans_segment(image, clusters=4)
        self.assertEqual(segmented.shape, image.shape)
        self.assertEqual(segmented.dtype, np.uint8)

    def test_watershed_returns_visible_boundaries(self):
        image = cv_demo.make_touching_objects()
        outlined, marker_count = cv_demo.watershed_separate(image)
        red_boundaries = np.all(outlined == np.array([0, 0, 255]), axis=2)
        self.assertEqual(marker_count, 3)
        self.assertGreater(int(red_boundaries.sum()), 0)


if __name__ == "__main__":
    unittest.main()
