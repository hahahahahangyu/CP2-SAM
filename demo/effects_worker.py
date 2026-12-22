"""Apply RobustSAM's five effects to one image (run with the .venv-degrade interpreter).

The effects need old library versions (imgaug 0.4, albumentations 1.3, numpy < 1.24),
so the demo calls this script in that environment instead of importing it.

    .venv-degrade/bin/python demo/effects_worker.py IN.png KEY OUT_DIR
writes OUT_DIR/<effect>.png for every effect in scripts/degrade.py.
"""
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from degrade import EFFECTS, degrade  # noqa: E402


def main() -> int:
    src, key, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    rgb = cv2.cvtColor(cv2.imread(str(src)), cv2.COLOR_BGR2RGB)
    for name in EFFECTS:
        img = degrade(rgb, name, key)
        cv2.imwrite(str(out / f"{name}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
