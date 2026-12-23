import numpy as np
from pathlib import Path

root = Path("data/dataset")
for label_dir in sorted(p for p in root.iterdir() if p.is_dir()):
    files = sorted(label_dir.glob("sample_*.npy"))
    ok = 0
    for f in files:
        a = np.load(f)
        if a.shape == (30, 258) and a.dtype == np.float32 and np.isfinite(a).all():
            ok += 1
    print(f"{label_dir.name:12s} files={len(files):3d} valid={ok:3d}")
    