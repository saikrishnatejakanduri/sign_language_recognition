"""Wrist- and shoulder-relative normalization for project landmark vectors."""

from __future__ import annotations

import numpy as np

from .landmarks import FEATURE_COUNT, HAND_LANDMARK_COUNT, POSE_LANDMARK_COUNT


HAND_FEATURE_COUNT = HAND_LANDMARK_COUNT * 3
POSE_FEATURE_START = 2 * HAND_FEATURE_COUNT
POSE_FEATURE_COUNT = POSE_LANDMARK_COUNT * 4
POSE_LANDMARK_STRIDE = 4
POSE_VISIBILITY_OFFSET = 3
LEFT_SHOULDER_INDEX = 11
RIGHT_SHOULDER_INDEX = 12
MIN_SHOULDER_SCALE = 1e-6


def normalize_feature_vector(frame_features: np.ndarray) -> np.ndarray:
    """Normalize one raw 258-value frame while preserving its feature order.

    Both hands and all pose coordinates use the 2D shoulder distance as the
    scale. Hands are centered on their own wrist; pose is centered on the
    shoulder midpoint. Pose visibility values are retained unchanged.

    If either shoulder is marked invisible or the shoulder distance is too
    small to use, all spatial coordinates are zeroed and pose visibility is
    preserved. This avoids applying an invented or inconsistent fallback scale.
    """

    try:
        raw_features = np.asarray(frame_features)
    except (TypeError, ValueError) as exc:
        raise ValueError("frame_features must be a numeric 258-value vector.") from exc

    if raw_features.shape != (FEATURE_COUNT,):
        raise ValueError(
            "frame_features must have shape ({},); got {}".format(
                FEATURE_COUNT, raw_features.shape
            )
        )
    if not np.issubdtype(raw_features.dtype, np.number) or np.issubdtype(
        raw_features.dtype, np.complexfloating
    ):
        raise ValueError("frame_features must contain real numeric values.")

    normalized = raw_features.astype(np.float64, copy=True)
    if not np.all(np.isfinite(normalized)):
        raise ValueError("frame_features must contain only finite values.")

    pose = normalized[POSE_FEATURE_START:].reshape(
        POSE_LANDMARK_COUNT, POSE_LANDMARK_STRIDE
    )
    left_shoulder = pose[LEFT_SHOULDER_INDEX]
    right_shoulder = pose[RIGHT_SHOULDER_INDEX]

    scale = float(
        np.hypot(
            right_shoulder[0] - left_shoulder[0],
            right_shoulder[1] - left_shoulder[1],
        )
    )
    shoulders_visible = (
        left_shoulder[POSE_VISIBILITY_OFFSET] > 0.0
        and right_shoulder[POSE_VISIBILITY_OFFSET] > 0.0
    )

    if not shoulders_visible or not np.isfinite(scale) or scale <= MIN_SHOULDER_SCALE:
        normalized[:POSE_FEATURE_START] = 0.0
        pose[:, :3] = 0.0
    else:
        shoulder_origin = (
            left_shoulder[:3] * 0.5 + right_shoulder[:3] * 0.5
        )
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for hand_start in (0, HAND_FEATURE_COUNT):
                hand = normalized[
                    hand_start : hand_start + HAND_FEATURE_COUNT
                ].reshape(HAND_LANDMARK_COUNT, 3)
                if np.any(hand):
                    hand[:] = (hand - hand[0]) / scale

            pose[:, :3] = (pose[:, :3] - shoulder_origin) / scale

    if not np.all(np.isfinite(normalized)):
        raise ValueError("Normalization produced non-finite coordinates.")

    with np.errstate(over="ignore", invalid="ignore"):
        output = normalized.astype(np.float32)
    if not np.all(np.isfinite(output)):
        raise ValueError("Normalized coordinates exceed the float32 range.")

    return output
