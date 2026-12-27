"""
Stage 0 diagnostics. Run from project root: python src/stage0_diagnostics.py
Outputs (outputs/stage0/):
    coverage.png             which months each series has
    stationarity.csv         ADF and KPSS on each transformed Stage 1 series (train and full sample)
    correlation_train.csv    correlation matrix of Stage 1 candidates, 2010-2019
    vif_train.csv            variance inflation factors, 2010-2019
    correlation_train.png    heatmap of the above
Decisions use the TRAINING sample only (2010-01 to 2019-12), as pre-registered.
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

warnings.filterwarnings("ignore")
import os
OUT = "outputs/stage0"; os.makedirs(OUT, exist_ok=True)
d = pd.read_csv("data/processed/gold_monthly.csv", index_col=0)
d.index = pd.PeriodIndex(d.index, freq="M")
LABELS = {"gold_ret": "Gold return", "C1_real10": "C1 Real yield", "C2_bei10": "C2 Breakeven", "C3_usd": "C3 Dollar",
          "C4_fedfunds": "C4 Fed funds", "C5_y2": "C5 2y yield", "C6_cpi": "C6 CPI", "C7_vix": "C7 VIX",
          "C8_gepu": "C8 Global EPU", "C9_gpr": "C9 Geopol. risk", "C10_spx": "C10 S&P 500", "C11_brent": "C11 Brent",
          "C12_tpu": "C12 Trade pol. unc."}
CAND = [c for c in LABELS if c != "gold_ret"]
train = d.loc["2010-01":"2019-12"]

# ---------------- coverage chart
cover_cols = ["gold_ret"] + CAND + ["S_cb_tonnes", "S_etf_total_flow_t", "P_mm_net_pct_oi", "P_gvz", "I_mumbai", "I_usdinr",
                                    "R_gold_futures", "R_proxyrate", "R_termprem"]
EXTRA = {"S_cb_tonnes": "Central bank buying (t)", "S_etf_total_flow_t": "ETF flows (t)", "P_mm_net_pct_oi": "CFTC positioning",
         "P_gvz": "Gold implied vol (GVZ)", "I_mumbai": "India: Mumbai price", "I_usdinr": "India: USD/INR",
         "R_gold_futures": "Rob.: gold futures", "R_proxyrate": "Rob.: SF Fed proxy rate", "R_termprem": "Rob.: term premium"}
names = [LABELS.get(c, EXTRA.get(c, c)) for c in cover_cols]
avail = d[cover_cols].notna().astype(int).T.values
fig, ax = plt.subplots(figsize=(11, 6.5), dpi=200)
ax.imshow(avail, aspect="auto", cmap=matplotlib.colors.ListedColormap(["#f2d5cc", "#2a78d6"]), interpolation="none")
ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8.5)
yrs = [i for i, p in enumerate(d.index) if p.month == 1]
ax.set_xticks(yrs); ax.set_xticklabels([str(d.index[i].year) for i in yrs], fontsize=8)
ax.axvline(119.5, color="#1f1f1e", lw=1.2, ls="--")
ax.text(60, -1.0, "Train 2010–2019", ha="center", fontsize=9, color="#1f1f1e")
ax.text(160, -1.0, "Test 2020–Oct 2026", ha="center", fontsize=9, color="#1f1f1e")
ax.set_title("Data coverage by month (blue = available, pink = missing)", loc="left", fontsize=12, fontweight="bold", pad=22)
for s in ax.spines.values(): s.set_visible(False)
fig.savefig(f"{OUT}/coverage.png", bbox_inches="tight", facecolor="white")

# ---------------- stationarity
rows = []
for c in ["gold_ret"] + CAND:
    for sample, df in [("train 2010-19", train), ("full 2010-26", d)]:
        x = df[c].dropna()
        adf_p = adfuller(x, autolag="AIC")[1]
        kpss_p = kpss(x, regression="c", nlags="auto")[1]
        verdict = "stationary" if (adf_p < 0.05 and kpss_p > 0.05) else ("stationary (ADF only)" if adf_p < 0.05 else "CHECK")
        rows.append(dict(series=LABELS[c], sample=sample, n=len(x), adf_p=round(adf_p, 4), kpss_p=round(kpss_p, 3), verdict=verdict))
st = pd.DataFrame(rows)
st.to_csv(f"{OUT}/stationarity.csv", index=False)

# ---------------- correlation and VIF (training sample)
X = train[CAND].dropna()
corr = X.corr().round(2)
corr.index = corr.columns = [LABELS[c] for c in CAND]
corr.to_csv(f"{OUT}/correlation_train.csv")
Xc = add_constant(X)
vif = pd.DataFrame({"variable": [LABELS[c] for c in CAND],
                    "VIF": [round(variance_inflation_factor(Xc.values, i + 1), 2) for i in range(len(CAND))]})
vif["flag"] = np.where(vif.VIF > 10, "serious (>10)", np.where(vif.VIF > 5, "watch (>5)", "ok"))
vif.to_csv(f"{OUT}/vif_train.csv", index=False)
gold_corr = train[["gold_ret"] + CAND].corr()["gold_ret"].drop("gold_ret").round(2)

fig, ax = plt.subplots(figsize=(8.5, 7), dpi=200)
cm = matplotlib.colors.LinearSegmentedColormap.from_list("div", ["#c2410c", "#f5f5f4", "#2a78d6"])
im = ax.imshow(corr.values, cmap=cm, vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.index, fontsize=8)
for i in range(len(corr)):
    for j in range(len(corr)):
        if i != j:
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(corr.values[i, j]) > 0.6 else "#1f1f1e")
ax.set_title("Correlation of Stage 1 candidates, training sample 2010–2019", loc="left", fontsize=11, fontweight="bold")
fig.colorbar(im, ax=ax, fraction=0.04)
fig.savefig(f"{OUT}/correlation_train.png", bbox_inches="tight", facecolor="white")

print(st.to_string(index=False))
print("\nVIF (train, n=%d):" % len(X)); print(vif.to_string(index=False))
pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(corr.index) for b in corr.columns[i + 1:] if abs(corr.loc[a, b]) >= 0.5]
print("\nPairs with |corr| >= 0.5:", pairs)
print("\nCorrelation with gold return (train), for information only:"); print(gold_corr.rename(index=LABELS).to_string())
