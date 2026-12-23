"""Staged (hierarchical) regression of RobustSAM's gap to SAM, and a leave-one-source-out check.

    python scripts/staged_regression.py
    -> results/staged_regression.csv, results/staged_regression_coefs.csv,
       results/leave_one_source_out.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
bench = pd.read_csv(ROOT / "results/benchmark_all.csv")
groups = pd.read_csv(ROOT / "data/groups/potholemix_groups.csv")
LEVELS = ["day", "mild", "medium", "severe"]
FMT = "%.4g"  # save numbers with 4 significant figures, so the files are easy to read

# one row per pothole and darkness level: d = RobustSAM IoU - SAM IoU
b = bench[bench.method.isin(["sam", "robustsam"]) & bench.level.isin(LEVELS)]
w = b.pivot_table(index=["image", "pothole_id", "level", "source", "gt_area", "img_area"],
                  columns="method", values="iou").reset_index()
w["d"] = w.robustsam - w.sam
w["log_size"] = np.log10(100 * w.gt_area / w.img_area)  # log10 of % of image covered
w["level"] = pd.Categorical(w.level, LEVELS)
w["group"] = w.image.map(dict(zip(groups.image, groups.group)))

BLOCKS = {"source": "C(source)", "size": "log_size", "darkness": "C(level)",
          "size x darkness": "log_size:C(level)"}
rows = []
for order in (["source", "size", "darkness", "size x darkness"],
              ["size", "source", "darkness", "size x darkness"]):
    terms, prev = [], None
    for stage, name in enumerate(order, 1):
        terms.append(BLOCKS[name])
        formula = "d ~ " + " + ".join(terms)
        fit = smf.ols(formula, data=w).fit()  # for R^2 and the F-change test
        clus = smf.ols(formula, data=w).fit(cov_type="cluster",
                                            cov_kwds={"groups": w.group})
        if prev is None:
            dr2, f_p, wald_p = fit.rsquared, fit.f_pvalue, clus.f_pvalue
        else:
            dr2 = fit.rsquared - prev.rsquared
            f_p = fit.compare_f_test(prev)[1]
            new = [p for p in fit.params.index if p not in prev.params.index]
            test = ", ".join(f"{p} = 0" for p in new)
            wald_p = float(clus.wald_test(test, scalar=True).pvalue)
        rows.append({"order": " > ".join(order), "stage": stage, "added": name,
                     "R2": fit.rsquared, "R2_change": dr2, "F_change_p": f_p,
                     "cluster_wald_p": wald_p, "n": int(fit.nobs)})
        prev = fit
pd.DataFrame(rows).to_csv(ROOT / "results/staged_regression.csv",
                          index=False, float_format=FMT)

# leave one source out: RobustSAM - SAM with a grouped bootstrap 95% CI
rng = np.random.default_rng(0)
loo = []
for src in sorted(w.source.unique()):
    for lv in LEVELS:
        s = w[(w.source != src) & (w.level == lv)]
        g = s.groupby("group").d.agg(["sum", "count"]).values
        idx = rng.integers(0, len(g), (2000, len(g)))
        boot = g[idx, 0].sum(1) / g[idx, 1].sum(1)
        loo.append({"left_out": src, "level": lv, "n": len(s), "groups": len(g),
                    "diff": s.d.mean(), "ci_lo": np.percentile(boot, 2.5),
                    "ci_hi": np.percentile(boot, 97.5)})
pd.DataFrame(loo).to_csv(ROOT / "results/leave_one_source_out.csv",
                         index=False, float_format=FMT)

# coefficients of the full model (group-clustered 95% CI)
full = smf.ols("d ~ C(source) + log_size + C(level) + log_size:C(level)", data=w).fit(
    cov_type="cluster", cov_kwds={"groups": w.group})
ci = full.conf_int()
coefs = pd.DataFrame({"coef": full.params, "ci_lo": ci[0], "ci_hi": ci[1],
                      "p": full.pvalues})
coefs.index = (coefs.index.str.replace("C(source)[T.", "source=")
               .str.replace("C(level)[T.", "level=").str.replace("]", ""))
coefs.to_csv(ROOT / "results/staged_regression_coefs.csv",
             index_label="term", float_format=FMT)
