
import numpy as np
from pathlib import Path

for gesture in ["HELLO", "HELP", "THANKS", "YES"]:
    folder = Path("data/dataset") / gesture

    print(f"\n--- {gesture} ---")

    for file in sorted(folder.glob("*.npy")):
        x = np.load(file)

        left = np.any(x[:, :63] != 0, axis=1).sum()
        right = np.any(x[:, 63:126] != 0, axis=1).sum()
        pose = np.any(x[:, 126:] != 0, axis=1).sum()

        print(
            file.name,
            f"Left: {left}/30",
            f"Right: {right}/30",
            f"Pose: {pose}/30"
        )
