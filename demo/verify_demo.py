"""Verification: the demo must reproduce the benchmark on a Pothole Mix image.

Runs demo/app.py's own `run` on one image with its ground-truth mask as the "traced outline",
the benchmark's box and the benchmark's image name as the seed key, then compares every
condition x method IoU (against the exact ground-truth mask) with results/benchmark_all.csv
and results/benchmark_effects.csv.
"""
import io, sys, zipfile
from pathlib import Path
import cv2, numpy as np, pandas as pd
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "demo")); sys.path.insert(0, str(REPO / "scripts"))
import app


img_path, mask_path, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
rgb = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
gt = cv2.imread(str(mask_path))[..., 2] > 0

ys, xs = np.nonzero(gt); box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
layer = np.zeros(gt.shape + (4,), np.uint8); layer[gt] = (239, 68, 68, 255)
editor = {"background": rgb, "layers": [layer], "composite": rgb}
conds = [c[0] for c in app.CONDITIONS]; meths = [app.METHOD_LABELS[m] for m in app._avail]
grid, summary, times, fig, zpath, _ = app.run(rgb, {"box": box}, editor, conds, meths, progress=lambda *a, **k: None, key=name)
z = zipfile.ZipFile(zpath); demo = pd.read_csv(io.BytesIO(z.read("results.csv")))
rows = []
for (c, label) in [(c[1], c[0]) for c in app.CONDITIONS]:
    for m in app._avail:
        pm = cv2.imdecode(np.frombuffer(z.read(f"masks/{c}_{m}.png"), np.uint8), 0) > 0
        rows.append({"level": c, "method": m, "demo_iou": float((pm & gt).sum() / (pm | gt).sum())})
d = pd.DataFrame(rows)
bench = pd.concat([pd.read_csv(REPO / "results/benchmark_all.csv"), pd.read_csv(REPO / "results/benchmark_effects.csv")])
bench = bench[bench.image == name].drop_duplicates(["level", "method"])[["level", "method", "iou"]]
d = d.merge(bench, on=["level", "method"], how="left").rename(columns={"iou": "bench_iou"})
d["abs_diff"] = (d.demo_iou - d.bench_iou).abs()
out = Path(sys.argv[4]) if len(sys.argv) > 4 else REPO / "results" / "demo_verification.csv"
d.round(5).to_csv(out, index=False)
cv2.imwrite(str(out.with_suffix(".png")), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)); fig.savefig(out.with_name(out.stem + "_chart.png"), dpi=150)
print(d.round(4).to_string()); print("max abs diff", d.abs_diff.max(), "mean", d.abs_diff.mean()); print(summary); print(times)
