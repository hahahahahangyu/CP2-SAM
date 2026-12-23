"""Shapiro-Wilk check of the paired differences that the Wilcoxon test uses.

The Wilcoxon test in analyze.py runs on group-averaged differences (one value per
group of repeat photographs). This script tests those same values for normality,
shows the Shapiro-Wilk W step by step (weights a_i from Royston's approximation,
the same one SciPy uses), and checks the result against scipy.stats.shapiro.

    python scripts/normality_check.py   ->  results/normality_check.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, shapiro, skew

ROOT = Path(__file__).resolve().parents[1]
bench = pd.read_csv(ROOT / "results/benchmark_all.csv")
groups = pd.read_csv(ROOT / "data/groups/potholemix_groups.csv")
bench["key"] = bench.image + "#" + bench.pothole_id.astype(str)
wide = bench.pivot_table(index=["key", "image"], columns=["method", "level"], values="iou").reset_index()
wide["group"] = wide["image"].map(dict(zip(groups.image, groups.group)))


def sw_weights(n: int) -> np.ndarray:
    """Shapiro-Wilk weights a_1..a_n (Royston 1992 approximation, n > 5)."""
    m = norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))
    mm = np.sum(m ** 2)
    u = 1 / np.sqrt(n)
    c = m / np.sqrt(mm)
    an = c[-1] + 0.221157 * u - 0.147981 * u**2 - 2.071190 * u**3 + 4.434685 * u**4 - 2.706056 * u**5
    an1 = c[-2] + 0.042981 * u - 0.293762 * u**2 - 1.752461 * u**3 + 5.682633 * u**4 - 3.582633 * u**5
    phi = (mm - 2 * m[-1] ** 2 - 2 * m[-2] ** 2) / (1 - 2 * an**2 - 2 * an1**2)
    a = m / np.sqrt(phi)
    a[-1], a[-2], a[0], a[1] = an, an1, -an, -an1
    return a


COMPARISONS = {
    "RobustSAM minus SAM, Severe": (("robustsam", "severe"), ("sam", "severe")),
    "Gamma + SAM minus SAM, Severe": (("gamma", "severe"), ("sam", "severe")),
    "SAM, Severe minus Day": (("sam", "severe"), ("sam", "day")),
}
rows = []
for name, (a_col, b_col) in COMPARISONS.items():
    d = pd.DataFrame({"d": wide[a_col] - wide[b_col], "g": wide["group"]}).dropna()
    x = np.sort(d.groupby("g").d.mean().values)          # the 651 values the Wilcoxon test uses
    n = len(x)
    a = sw_weights(n)
    num = np.sum(a * x) ** 2                              # numerator of W
    den = np.sum((x - x.mean()) ** 2)                     # denominator of W
    W_scipy, p = shapiro(x)
    rows.append({"comparison": name, "n_groups": n, "mean": x.mean(), "min": x[0], "max": x[-1],
                 "a_1": a[0], "a_2": a[1], "a_n": a[-1], "sum_a_x": np.sum(a * x), "numerator": num,
                 "denominator": den, "W_by_hand": num / den, "W_scipy": W_scipy, "p_value": p,
                 "skewness": skew(x), "share_below_minus_0.5": np.mean(x < -0.5)})
out = pd.DataFrame(rows)
out.to_csv(ROOT / "results/normality_check.csv", index=False)
pd.set_option("display.width", 200)
print(out.T.to_string())
