import sys
import unittest
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sign_language.landmarks import FEATURE_COUNT
from sign_language.normalization import normalize_feature_vector


HAND_FEATURE_COUNT = 21 * 3
POSE_START = 2 * HAND_FEATURE_COUNT


def valid_frame_features():
    features = np.zeros(FEATURE_COUNT, dtype=np.float32)
    pose = features[POSE_START:].reshape(33, 4)
    pose[:, 3] = 0.6
    pose[0, :3] = [0.5, 0.6, 0.5]
    pose[11] = [0.2, 0.2, 0.1, 0.9]
    pose[12] = [0.6, 0.2, 0.3, 0.8]

    left_hand = features[:HAND_FEATURE_COUNT].reshape(21, 3)
    left_hand[0] = [0.1, 0.2, 0.3]
    left_hand[1] = [0.3, 0.4, 0.5]

    right_hand = features[
        HAND_FEATURE_COUNT : 2 * HAND_FEATURE_COUNT
    ].reshape(21, 3)
    right_hand[0] = [0.7, 0.6, 0.5]
    right_hand[2] = [0.5, 0.4, 0.3]
    return features


class NormalizeFeatureVectorTests(unittest.TestCase):
    def test_normalizes_hands_and_pose_in_existing_order(self):
        features = valid_frame_features()

        normalized = normalize_feature_vector(features)

        self.assertEqual(normalized.shape, (258,))
        self.assertEqual(normalized.dtype, np.float32)
        np.testing.assert_allclose(normalized[0:3], [0, 0, 0], atol=1e-6)
        np.testing.assert_allclose(
            normalized[3:6], [0.5, 0.5, 0.5], atol=1e-6
        )
        np.testing.assert_allclose(normalized[63:66], [0, 0, 0], atol=1e-6)
        np.testing.assert_allclose(
            normalized[69:72], [-0.5, -0.5, -0.5], atol=1e-6
        )
        np.testing.assert_allclose(
            normalized[126:129], [0.25, 1.0, 0.75], atol=1e-6
        )
        np.testing.assert_array_equal(
            normalized[POSE_START + 3 :: 4],
            features[POSE_START + 3 :: 4],
        )
        self.assertTrue(np.all(np.isfinite(normalized)))

    def test_normalization_is_invariant_to_uniform_coordinate_scaling(self):
        features = valid_frame_features()
        scaled_features = features.copy()
        scaled_features[: 2 * HAND_FEATURE_COUNT] *= 2.0
        scaled_pose = scaled_features[POSE_START:].reshape(33, 4)
        scaled_pose[:, :3] *= 2.0

        np.testing.assert_allclose(
            normalize_feature_vector(features),
            normalize_feature_vector(scaled_features),
            atol=1e-6,
        )

    def test_missing_hand_block_remains_zero(self):
        features = valid_frame_features()
        features[:HAND_FEATURE_COUNT] = 0.0

        normalized = normalize_feature_vector(features)

        self.assertTrue(np.all(normalized[:HAND_FEATURE_COUNT] == 0.0))
        self.assertFalse(
            np.all(normalized[HAND_FEATURE_COUNT : 2 * HAND_FEATURE_COUNT] == 0.0)
        )

    def test_unusable_shoulder_scale_zeros_coordinates_and_preserves_visibility(self):
        for invalid_scale in ("zero_width", "invisible_shoulder"):
            with self.subTest(invalid_scale=invalid_scale):
                features = valid_frame_features()
                pose = features[POSE_START:].reshape(33, 4)
                if invalid_scale == "zero_width":
                    pose[12, :3] = pose[11, :3]
                else:
                    pose[11, 3] = 0.0

                normalized = normalize_feature_vector(features)

                self.assertTrue(np.all(normalized[:POSE_START] == 0.0))
                normalized_pose = normalized[POSE_START:].reshape(33, 4)
                self.assertTrue(np.all(normalized_pose[:, :3] == 0.0))
                np.testing.assert_array_equal(
                    normalized_pose[:, 3], pose[:, 3]
                )
                self.assertTrue(np.all(np.isfinite(normalized)))

    def test_missing_pose_does_not_use_an_invented_scale(self):
        features = np.zeros(FEATURE_COUNT, dtype=np.float32)
        features[0:3] = [0.2, 0.3, 0.4]

        normalized = normalize_feature_vector(features)

        self.assertTrue(np.all(normalized[:POSE_START] == 0.0))
        self.assertTrue(np.all(normalized[POSE_START:] == 0.0))

    def test_rejects_wrong_shape_and_non_finite_values(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            normalize_feature_vector(np.zeros((30, FEATURE_COUNT)))

        features = valid_frame_features()
        features[10] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            normalize_feature_vector(features)


if __name__ == "__main__":
    unittest.main()
