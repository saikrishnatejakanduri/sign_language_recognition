
from pathlib import Path
import numpy as np

dataset = Path("data/dataset")

for folder in sorted(dataset.iterdir()):
    if not folder.is_dir():
        continue

    files = list(folder.glob("*.npy"))

    print(f"\nGesture: {folder.name}")
    print(f"Total samples: {len(files)}")

    for file in files:
        try:
            data = np.load(file)
            valid = (
                data.shape == (30, 258)
                and np.isfinite(data).all()
            )

            print(
                f"{file.name} | Shape: {data.shape} | "
                f"{'VALID' if valid else 'INVALID'}"
            )

        except Exception as e:
            print(f"{file.name} | ERROR: {e}")
