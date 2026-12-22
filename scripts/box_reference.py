#!/usr/bin/env python3
"""'Fill the box' reference: score the box prompt itself as if it were the predicted mask.

No model or image is needed. Every box prompt in Pothole Mix is the tightest box around the
correct mask (potholemix.py, inclusive corners), so the correct mask lies fully inside it and

    IoU(filled box, correct mask) = correct area / box area.

Reads   results/benchmark_all.csv, data/groups/potholemix_groups.csv
Writes  results/tables_ch4/box_reference.csv
Run from the repo root:  python scripts/box_reference.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import SEED, SIZE_EDGES, SIZE_LABELS, cluster_boot, load_groups

REPO = Path(__file__).resolve().parents[1]
METHODS = [("sam", "day"), ("sam", "severe"), ("gamma", "severe")]


def main() -> None:
    df = pd.read_csv(REPO / "results" / "benchmark_all.csv")
    df["key"] = df["image"] + "#" + df["pothole_id"].astype(str)
    base = df[(df.level == "day") & (df.method == "sam")].set_index("key").copy()
    base["unit"] = base["image"].map(load_groups(REPO / "data" / "groups" / "potholemix_groups.csv"))
    w, h = base.box_x2 - base.box_x1 + 1, base.box_y2 - base.box_y1 + 1
    base["box"] = base.gt_area / (w * h)
    assert base.box.between(0, 1).all() and base.unit.notna().all()
    base["size"] = pd.cut(base.gt_area / base.img_area, SIZE_EDGES, labels=SIZE_LABELS, right=False).astype(str)
    for m, lv in METHODS:
        base[f"{m}_{lv}"] = df[(df.method == m) & (df.level == lv)].set_index("key").iou

    rng = np.random.default_rng(SEED)
    parts = [("source", s, g) for s, g in base.groupby("source")]
    parts += [("size", s, base[base["size"] == s]) for s in SIZE_LABELS]
    parts += [("all", "all", base)]
    rows = []
    for kind, name, g in parts:
        r = {"by": kind, "name": name, "n": len(g), "groups": g.unit.nunique(), "filled_box": g.box.mean()}
        r["filled_box_lo"], r["filled_box_hi"] = cluster_boot(g.box.values, g.unit.values, rng)
        for m, lv in METHODS:
            c, d = f"{m}_{lv}", (g[f"{m}_{lv}"] - g.box).values
            r[c] = g[c].mean()
            r[f"{c}_minus_box"] = d.mean()
            r[f"{c}_minus_box_lo"], r[f"{c}_minus_box_hi"] = cluster_boot(d, g.unit.values, rng)
        rows.append(r)
    out = REPO / "results" / "tables_ch4" / "box_reference.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(6).to_csv(out, index=False)
    print(pd.DataFrame(rows).round(3).T.to_string())


if __name__ == "__main__":
    main()
