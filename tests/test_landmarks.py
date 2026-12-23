import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sign_language.landmarks import FEATURE_COUNT, extract_feature_vector


def landmark_list(count, offset, visibility=None):
    landmarks = []
    for index in range(count):
        point = {
            "x": offset + index,
            "y": offset + index + 0.1,
            "z": offset + index + 0.2,
        }
        if visibility is not None:
            point["visibility"] = visibility + index / 100.0
        landmarks.append(SimpleNamespace(**point))
    return SimpleNamespace(landmark=landmarks)


class ExtractFeatureVectorTests(unittest.TestCase):
    def test_feature_layout_and_dtype(self):
        results = SimpleNamespace(
            left_hand_landmarks=landmark_list(21, 100),
            right_hand_landmarks=landmark_list(21, 200),
            pose_landmarks=landmark_list(33, 300, visibility=0.5),
        )

        features = extract_feature_vector(results)

        self.assertEqual(features.shape, (258,))
        self.assertEqual(features.size, FEATURE_COUNT)
        self.assertEqual(features.dtype, np.float32)
        np.testing.assert_allclose(features[0:3], [100, 100.1, 100.2])
        np.testing.assert_allclose(features[60:63], [120, 120.1, 120.2])
        np.testing.assert_allclose(features[63:66], [200, 200.1, 200.2])
        np.testing.assert_allclose(features[123:126], [220, 220.1, 220.2])
        np.testing.assert_allclose(features[126:130], [300, 300.1, 300.2, 0.5])
        np.testing.assert_allclose(features[254:258], [332, 332.1, 332.2, 0.82])

    def test_missing_detections_are_zero_filled_without_changing_shape(self):
        results = SimpleNamespace(
            left_hand_landmarks=None,
            right_hand_landmarks=landmark_list(21, 1),
            pose_landmarks=None,
        )

        features = extract_feature_vector(results)

        self.assertEqual(features.shape, (258,))
        self.assertTrue(np.all(features[0:63] == 0))
        self.assertTrue(np.all(features[126:258] == 0))
        self.assertFalse(np.all(features[63:126] == 0))

    def test_rejects_landmark_count_mismatch(self):
        results = SimpleNamespace(
            left_hand_landmarks=landmark_list(20, 1),
            right_hand_landmarks=None,
            pose_landmarks=None,
        )

        with self.assertRaisesRegex(ValueError, "exactly 21 landmarks"):
            extract_feature_vector(results)

    def test_rejects_non_finite_coordinates(self):
        malformed = landmark_list(21, 1)
        malformed.landmark[3].x = float("nan")
        results = SimpleNamespace(
            left_hand_landmarks=malformed,
            right_hand_landmarks=None,
            pose_landmarks=None,
        )

        with self.assertRaisesRegex(ValueError, "non-finite"):
            extract_feature_vector(results)


if __name__ == "__main__":
    unittest.main()
