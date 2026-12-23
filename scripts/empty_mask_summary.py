"""Short summary of the RobustSAM empty-mask checks (Figure 4.25 in the report).

    python scripts/empty_mask_summary.py
    -> results/tables_ch4/empty_mask_checks.csv

Reads the finished re-run in results/diag_empty/cases.csv. No model is run.
One row per check. One column per source and prompt for the 120 empty cases,
and a last column for the 36 cases that were not empty.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {"pothole600": "pothole600", "cracks-and-potholes-in-road": "CPRID",
           "cnr-road-dataset": "web"}

d = pd.read_csv(ROOT / "results/diag_empty/cases.csv")
d["pixel_diff"] = (d.pipeline_area - d.official_area).abs()


def checks(x: pd.DataFrame, empty: bool = True) -> dict:
    pts = x.pts_in_gt.dropna()  # e.g. 1/1/1 = all three points are inside the pothole
    return {
        "cases re-run": str(len(x)),
        "also empty in the official code": str((x.official_area == 0).sum()),
        "largest difference in mask (px)": str(x.pixel_diff.max()),
        "largest prompt position error (px)": f"{x.coord_err_px1024.max():.2f}",
        "cases with a point outside pothole": str((pts != "1/1/1").sum()) if len(pts) else "-",
        "cases with another usable mask slot": str(x.mm_any_nonempty.sum()) if empty else "-",
        "quality score (median)": f"{x.iou_pred.median():.2f}",
        "highest raw score (median)": f"{x.max_logit_img.median():.2f}" if empty else "-",
        "highest raw score (lowest case)": f"{x.max_logit_img.min():.2f}" if empty else "-",
        "mean IoU if the cut-off were -2": f"{x['iou_t-2'].mean():.2f}" if empty else "-",
    }


cols = {f"{name} {p}": checks(d[d.was_empty & (d.source == s) & (d.prompt == p)])
        for s, name in SOURCES.items() for p in ("box", "3pt")}
cols["not empty"] = checks(d[~d.was_empty], empty=False)
out = pd.DataFrame(cols)
out.to_csv(ROOT / "results/tables_ch4/empty_mask_checks.csv", index_label="check")
print(out.to_string())
