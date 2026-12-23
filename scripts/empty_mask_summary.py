"""Short summary of the RobustSAM empty-mask checks (Figure 4.25 in the report).

    python scripts/empty_mask_summary.py
    -> results/tables_ch4/empty_mask_checks.csv

Reads the finished re-run in results/diag_empty/cases.csv. No model is run.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {"pothole600": "pothole600", "cracks-and-potholes-in-road": "CPRID",
           "cnr-road-dataset": "web"}

d = pd.read_csv(ROOT / "results/diag_empty/cases.csv")
d["pixel_diff"] = (d.pipeline_area - d.official_area).abs()


def row(case, source, prompt, x):
    empty = case == "empty"
    return {
        "case": case, "source": source, "prompt": prompt, "n": len(x),
        "official_empty": int((x.official_area == 0).sum()),  # also empty with RobustSAM's own code
        "max_pixel_diff": int(x.pixel_diff.max()),            # our mask against the official mask
        "max_coord_error": round(x.coord_err_px1024.max(), 2),  # pixels, after resizing to 1024
        "other_slots_used": int(x.mm_any_nonempty.sum()) if empty else "",
        "quality_score": round(x.iou_pred.median(), 2),
        "top_score_median": round(x.max_logit_img.median(), 2) if empty else "",
        "top_score_min": round(x.max_logit_img.min(), 2) if empty else "",
        "iou_cutoff_-2": round(x["iou_t-2"].mean(), 2) if empty else "",
    }


rows = [row("empty", name, p, d[d.was_empty & (d.source == s) & (d.prompt == p)])
        for s, name in SOURCES.items() for p in ("box", "3pt")]
rows.append(row("not empty", "all", "both", d[~d.was_empty]))
out = pd.DataFrame(rows)
out.to_csv(ROOT / "results/tables_ch4/empty_mask_checks.csv", index=False)
print(out.to_string(index=False))
