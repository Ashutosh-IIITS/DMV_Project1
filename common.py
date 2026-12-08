"""Shared helpers: audit, outliers, binning, redundancy, normalisation, discretisation, plotting."""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import chi2_contingency
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
from sklearn.tree import DecisionTreeClassifier


class Tee:
    """Mirror console output into a report file (for the hardcopy)."""
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8"); self.o = sys.stdout
    def write(self, s): self.o.write(s); self.f.write(s)
    def flush(self): self.o.flush(); self.f.flush()
    def close(self): sys.stdout = self.o; self.f.close()


def banner(t):
    print("\n" + "=" * 72 + f"\n{t}\n" + "=" * 72)


def audit(df, sentinels=()):
    """Veracity audit: shape, missing, duplicates, sentinel counts."""
    print(f"Shape: {df.shape} | Exact duplicate rows: {df.duplicated().sum()}")
    miss = pd.DataFrame({"Missing": df.isnull().sum(),
                         "Missing_%": (df.isnull().mean() * 100).round(2)})
    print(miss.to_string())
    for col, val in sentinels:
        print(f"Sentinel {val} in '{col}': {(df[col] == val).sum()}")


def outlier_report(s, name):
    """Z-score (|z|>3) vs Tukey IQR fences. Returns the IQR fences."""
    s = s.dropna()
    z_out = s[np.abs(stats.zscore(s)) > 3]
    q1, q3 = np.percentile(s, [25, 75]); iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    iqr_out = s[(s < lo) | (s > hi)]
    print(f"[{name}] Q1={q1:.2f} Q3={q3:.2f} IQR={iqr:.2f} fences=[{lo:.2f}, {hi:.2f}]")
    print(f"[{name}] Z-score outliers: {len(z_out)} | Tukey IQR outliers: {len(iqr_out)}")
    return lo, hi


def smooth_by_bin_means(s, k=5):
    """Equal-depth binning, smoothing by bin means."""
    s = s.sort_values()
    bins = pd.qcut(s.rank(method="first"), k, labels=False)
    return s.groupby(bins).transform("mean").reindex(s.index)


def redundancy_numeric(df, cols, thr=0.90):
    corr = df[cols].corr().round(3)
    print(corr.to_string())
    flagged = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            if abs(corr.iloc[i, j]) > thr:
                flagged.append((cols[i], cols[j], corr.iloc[i, j]))
                print(f"FLAGGED redundant: {cols[i]} & {cols[j]} (r={corr.iloc[i, j]:.3f}) -> drop '{cols[j]}'")
    if not flagged:
        print(f"No pair with |r| > {thr}")
    return corr, flagged


def chi2_pair(df, a, b):
    ct = pd.crosstab(df[a], df[b])
    chi2, p, dof, _ = chi2_contingency(ct)
    verdict = "DEPENDENT" if p < 0.05 else "INDEPENDENT"
    print(f"{a} vs {b}: chi2={chi2:.2f}, dof={dof}, p={p:.3e} -> {verdict}")
    return chi2, p


def normalise_compare(s):
    """Min-Max / Z-score / Robust / Decimal scaling; report spread of the central 90% of data."""
    x = s.dropna().values.astype(float); col = x.reshape(-1, 1)
    j = int(np.ceil(np.log10(np.max(np.abs(x)))))
    out = pd.DataFrame({"Min_Max": MinMaxScaler().fit_transform(col).ravel(),
                        "Z_Score": StandardScaler().fit_transform(col).ravel(),
                        "Robust": RobustScaler().fit_transform(col).ravel(),
                        "Decimal": x / 10 ** j})
    lo, hi = np.percentile(x, [5, 95])
    mask = (x >= lo) & (x <= hi)
    spread = (out[mask].max() - out[mask].min()).round(3)
    print("Spread of central 90% of values under each scheme (bigger = outlier hurts less):")
    print(spread.to_string())
    return out


def dt_discretise(x, y, depth=2, min_leaf=30):
    """Supervised entropy-based discretisation using a shallow decision tree."""
    dt = DecisionTreeClassifier(criterion="entropy", max_depth=depth,
                                min_samples_leaf=min_leaf, random_state=42)
    dt.fit(x.to_frame(), y)
    th = sorted(set(float(t) for t in dt.tree_.threshold[dt.tree_.feature >= 0].round(2)))
    bins = pd.cut(x, [-np.inf] + th + [np.inf])
    summ = pd.DataFrame({"n": y.groupby(bins, observed=True).size(),
                         "target_rate_%": (y.groupby(bins, observed=True).mean() * 100).round(1)})
    print(f"Entropy-optimal cut points for {x.name}: {th}")
    print(summ.to_string())
    return th


def tufte(ax, grid=False):
    """Tufte-style: remove chart junk."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(grid)


def ecdf(ax, s, label):
    s = np.sort(s.dropna().values)
    ax.step(s, np.arange(1, len(s) + 1) / len(s), where="post", label=label)
