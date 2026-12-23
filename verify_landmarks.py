
import cv2
import numpy as np
from sign_language.landmarks import HolisticLandmarkExtractor

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

with HolisticLandmarkExtractor() as extractor:
    frame_count = 0

    while True:
        success, frame = camera.read()

        if not success:
            break

        result = extractor.process_frame(frame)
        features = result.features

        left = np.count_nonzero(features[0:63])
        right = np.count_nonzero(features[63:126])
        pose = np.count_nonzero(features[126:258])

        frame_count += 1

        if frame_count % 15 == 0:
            print(
                f"Left hand: {left}/63 | "
                f"Right hand: {right}/63 | "
                f"Pose: {pose}/132"
            )

        cv2.imshow("Hand Detection Test", result.annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

camera.release()
cv2.destroyAllWindows()
