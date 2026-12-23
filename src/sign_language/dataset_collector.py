
"""Webcam-based sign-language dataset collection."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np

from .landmarks import HolisticLandmarkExtractor
from .normalization import normalize_feature_vector


FRAMES_PER_SAMPLE = 30
FEATURE_COUNT = 258
MIN_HAND_FRAMES = 20

DATASET_DIR = Path(__file__).resolve().parents[2] / "data" / "dataset"


def collect_sample(
    label: str,
    camera_index: int = 0,
    frames_per_sample: int = FRAMES_PER_SAMPLE,
) -> Path | None:
    """Capture and save one labelled sign-language sample."""

    if not re.fullmatch(r"[A-Za-z0-9_-]+", label):
        raise ValueError(
            "Label must contain only letters, numbers, _ or -."
        )

    if frames_per_sample <= 0:
        raise ValueError("frames_per_sample must be positive.")

    min_required = min(
        MIN_HAND_FRAMES,
        frames_per_sample
    )

    label = label.upper()

    label_dir = DATASET_DIR / label
    label_dir.mkdir(parents=True, exist_ok=True)

    existing = list(label_dir.glob("sample_*.npy"))

    sample_numbers = []

    for file in existing:
        match = re.fullmatch(r"sample_(\d+)", file.stem)
        if match:
            sample_numbers.append(int(match.group(1)))

    sample_number = max(sample_numbers, default=0) + 1

    output_path = label_dir / "sample_{:03d}.npy".format(
        sample_number
    )

    frames = []

    with HolisticLandmarkExtractor() as extractor:

        camera = cv2.VideoCapture(
            camera_index,
            cv2.CAP_DSHOW
        )

        if not camera.isOpened():
            camera.release()
            raise RuntimeError(
                "Could not open webcam at index {}.".format(camera_index)
            )

        try:
            print("Gesture label:", label)
            print("Press SPACE to start recording.")
            print("Press Q to cancel.")

            # Preview before recording
            while True:
                success, frame = camera.read()

                if not success or frame is None:
                    raise RuntimeError(
                        "Could not read webcam frame."
                    )

                result = extractor.process_frame(frame)

                display = result.annotated_frame.copy()

                cv2.putText(
                    display,
                    "Label: {}".format(label),
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )

                cv2.putText(
                    display,
                    "SPACE: Start recording | Q: Cancel",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

                cv2.imshow("Dataset Collection", display)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    print("Collection cancelled.")
                    return None

                if key == ord(" "):
                    break

            print("Recording started!")

            # Capture the required number of frames
            while len(frames) < frames_per_sample:

                success, frame = camera.read()

                if not success or frame is None:
                    raise RuntimeError(
                        "Could not read webcam frame."
                    )

                result = extractor.process_frame(frame)

                normalized = normalize_feature_vector(
                    result.features
                )

                normalized = np.asarray(
                    normalized,
                    dtype=np.float32
                )

                if normalized.shape != (FEATURE_COUNT,):
                    raise ValueError(
                        "Expected 258 features, got {}".format(
                            normalized.shape
                        )
                    )

                if not np.isfinite(normalized).all():
                    raise ValueError(
                        "Invalid feature values detected."
                    )

                frames.append(normalized)

                display = result.annotated_frame.copy()

                cv2.putText(
                    display,
                    "Recording: {}/{}".format(
                        len(frames),
                        frames_per_sample
                    ),
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )

                cv2.putText(
                    display,
                    "Keep your hands visible",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

                cv2.imshow("Dataset Collection", display)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Collection cancelled.")
                    return None

        finally:
            camera.release()
            cv2.destroyAllWindows()

    # Convert captured frames into a NumPy array
    sample = np.stack(frames).astype(np.float32)

    expected_shape = (
        frames_per_sample,
        FEATURE_COUNT
    )

    if sample.shape != expected_shape:
        raise RuntimeError(
            "Unexpected sample shape: {}".format(sample.shape)
        )

    if not np.isfinite(sample).all():
        raise ValueError(
            "Sample contains invalid numerical values."
        )

    # Check how many frames contain hand landmarks
    hand_frames = int(
        np.any(sample[:, :126] != 0, axis=1).sum()
    )

    print(
        "Hand detected in {}/{} frames.".format(
            hand_frames,
            frames_per_sample
        )
    )

    if hand_frames < min_required:
        print(
            "REJECTED: Insufficient hand detection. "
            "Please record again."
        )
        return None

    # Save sample
    np.save(output_path, sample)

    print("\nSample saved successfully!")
    print("Label:", label)
    print("File:", output_path)
    print("Shape:", sample.shape)
    print("Hand frames:", hand_frames)

    return output_path


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Collect labelled sign-language samples."
    )

    parser.add_argument(
        "--label",
        required=True,
        help="Gesture label, e.g. HELLO"
    )

    parser.add_argument(
        "--camera-index",
        type=int,
        default=0
    )

    parser.add_argument(
        "--frames",
        type=int,
        default=FRAMES_PER_SAMPLE
    )

    args = parser.parse_args()

    collect_sample(
        label=args.label,
        camera_index=args.camera_index,
        frames_per_sample=args.frames
    )


if __name__ == "__main__":
    main()
