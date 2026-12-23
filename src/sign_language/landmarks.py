
"""MediaPipe Holistic landmark extraction and webcam preview."""

from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np


# Landmark configuration
HAND_LANDMARK_COUNT = 21
POSE_LANDMARK_COUNT = 33

LEFT_HAND_FEATURES = HAND_LANDMARK_COUNT * 3
RIGHT_HAND_FEATURES = HAND_LANDMARK_COUNT * 3
POSE_FEATURES = POSE_LANDMARK_COUNT * 4

FEATURE_COUNT = (
    LEFT_HAND_FEATURES
    + RIGHT_HAND_FEATURES
    + POSE_FEATURES
)

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils


@dataclass
class LandmarkResult:
    features: np.ndarray
    annotated_frame: np.ndarray


def _landmark_block(landmarks, count, include_visibility=False):
    """Convert landmarks into a flat NumPy array."""

    multiplier = 4 if include_visibility else 3
    expected_size = count * multiplier

    if landmarks is None:
        return np.zeros(expected_size, dtype=np.float32)

    values = []

    for landmark in landmarks.landmark:
        values.extend([
            landmark.x,
            landmark.y,
            landmark.z
        ])

        if include_visibility:
            values.append(landmark.visibility)

    result = np.asarray(values, dtype=np.float32)

    if result.size != expected_size:
        return np.zeros(expected_size, dtype=np.float32)

    return result


def extract_feature_vector(results):
    """Extract 258 features from MediaPipe Holistic results.

    Feature layout:
    0-62:     Left hand (21 landmarks x 3)
    63-125:   Right hand (21 landmarks x 3)
    126-257:  Pose (33 landmarks x 4)
    """

    left_hand = _landmark_block(
        results.left_hand_landmarks,
        HAND_LANDMARK_COUNT
    )

    right_hand = _landmark_block(
        results.right_hand_landmarks,
        HAND_LANDMARK_COUNT
    )

    pose = _landmark_block(
        results.pose_landmarks,
        POSE_LANDMARK_COUNT,
        include_visibility=True
    )

    features = np.concatenate([
        left_hand,
        right_hand,
        pose
    ]).astype(np.float32)

    if features.shape != (FEATURE_COUNT,):
        raise ValueError(
            f"Expected {FEATURE_COUNT} features, got {features.shape}"
        )

    if not np.isfinite(features).all():
        raise ValueError("Non-finite landmark values detected.")

    return features


class HolisticLandmarkExtractor:
    """Extract hand and pose landmarks using MediaPipe Holistic."""

    def __init__(self):
        self.holistic = mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            refine_face_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    def process_frame(self, frame):
        """Process one BGR webcam frame."""

        if frame is None:
            raise ValueError("Input frame is empty.")

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        rgb_frame.flags.writeable = False

        results = self.holistic.process(rgb_frame)

        rgb_frame.flags.writeable = True

        features = extract_feature_vector(results)

        annotated_frame = frame.copy()

        # Draw pose landmarks
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                annotated_frame,
                results.pose_landmarks,
                mp_holistic.POSE_CONNECTIONS
            )

        # Draw left hand landmarks
        if results.left_hand_landmarks:
            mp_drawing.draw_landmarks(
                annotated_frame,
                results.left_hand_landmarks,
                mp_holistic.HAND_CONNECTIONS
            )

        # Draw right hand landmarks
        if results.right_hand_landmarks:
            mp_drawing.draw_landmarks(
                annotated_frame,
                results.right_hand_landmarks,
                mp_holistic.HAND_CONNECTIONS
            )

        return LandmarkResult(
            features=features,
            annotated_frame=annotated_frame
        )

    def close(self):
        """Release MediaPipe resources."""
        self.holistic.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def run_webcam_preview(camera_index=0):
    """Open webcam and display MediaPipe landmark detection."""

    camera = cv2.VideoCapture(
        camera_index,
        cv2.CAP_DSHOW
    )

    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Could not open webcam at index {camera_index}."
        )

    print("Webcam opened successfully.")
    print("Press Q or ESC to close the preview.")

    try:
        with HolisticLandmarkExtractor() as extractor:

            while True:
                success, frame = camera.read()

                if not success or frame is None:
                    print("Warning: Failed to read a webcam frame.")
                    break

                result = extractor.process_frame(frame)

                cv2.imshow(
                    "Sign Language - MediaPipe Holistic",
                    result.annotated_frame
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q") or key == 27:
                    break

    finally:
        camera.release()
        cv2.destroyAllWindows()

    print("Webcam preview closed.")


if __name__ == "__main__":
    run_webcam_preview(camera_index=0)
