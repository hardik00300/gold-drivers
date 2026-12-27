"""
Stage 6C (Amendment 6, docs/preregistration.md section 17): are the 2022-26 rules breaking down in 2026?
Run from project root (after stage2d):  python side_paths/src/stage6c_2026.py
Month-end design, 2022-01 to 2026-10: gold return = a + b * real-yield change + c * dollar change.
Test 1: HAC Wald test of 2026 shifts in a, b, c (decision, p < 0.05). Test 2: recursive CUSUM. Test 3: rolling 24-month
coefficients and buyer indicators, 2026 vs 2022-25. Outputs: side_paths/outputs/stage6c/
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "side_paths/outputs/stage6c"; os.makedirs(OUT, exist_ok=True)
e = pd.read_csv("data/processed/gold_monthend.csv", index_col=0); e.index = pd.PeriodIndex(e.index, freq="M")
d = pd.DataFrame({"gold": e.gold_ret, "ry": 100 * e.lvl_C1_real10.diff(), "usd": 100 * np.log(e.lvl_C3_usd).diff()}).dropna()
s = d.loc["2022-01":"2026-10"].copy()
s["y26"] = (s.index.year == 2026).astype(float)

# ---------------- Test 1: Chow-type break at Jan 2026, HAC
X = pd.DataFrame({"ry": s.ry, "usd": s.usd, "y26": s.y26, "ry_x26": s.ry * s.y26, "usd_x26": s.usd * s.y26})
m = sm.OLS(s.gold, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
w = m.wald_test("y26 = 0, ry_x26 = 0, usd_x26 = 0", scalar=True)
t1 = pd.DataFrame({"term": ["Drift (% a month)", "Real yield (% per +25 bp)", "Dollar (% per +1.5%)"],
                   "2022-25": [m.params.const, 25 * m.params.ry, 1.5 * m.params.usd],
                   "2026": [m.params.const + m.params.y26, 25 * (m.params.ry + m.params.ry_x26), 1.5 * (m.params.usd + m.params.usd_x26)],
                   "p_change": [m.pvalues.y26, m.pvalues.ry_x26, m.pvalues.usd_x26]}).round(3)
t1.loc[len(t1)] = ["Joint test (all three)", np.nan, np.nan, round(float(w.pvalue), 4)]
t1.to_csv(f"{OUT}/test1_break_2026.csv", index=False)
breaking = float(w.pvalue) < 0.05

# ---------------- Test 2: recursive CUSUM (statsmodels RecursiveLS, 5% bounds)
rls = sm.RecursiveLS(s.gold, sm.add_constant(s[["ry", "usd"]])).fit()
cus = pd.Series(rls.cusum, index=s.index[-len(rls.cusum):])
lo2, hi2 = rls._cusum_significance_bounds(alpha=0.05)          # straight lines, given at the first and last point
lo, hi = np.linspace(lo2[0], lo2[1], len(cus)), np.linspace(hi2[0], hi2[1], len(cus))
cross = bool(((cus.values < lo) | (cus.values > hi)).any())
cus.round(3).to_csv(f"{OUT}/test2_recursive_cusum.csv")

# ---------------- Test 3a: rolling 24-month coefficients
roll = []
for i in range(24, len(d) + 1):
    w_ = d.iloc[i - 24:i]
    if w_.index[-1] < pd.Period("2012-01", freq="M"): continue
    r = sm.OLS(w_.gold, sm.add_constant(w_[["ry", "usd"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 2})
    roll.append({"month_end": w_.index[-1], "ry_per_25bp": 25 * r.params.ry, "ry_se": 25 * r.bse.ry,
                 "usd_per_1.5pct": 1.5 * r.params.usd, "usd_se": 1.5 * r.bse.usd, "drift": r.params.const})
RO = pd.DataFrame(roll).set_index("month_end"); RO.round(3).to_csv(f"{OUT}/test3_rolling24.csv")

# ---------------- Test 3b: buyer indicators, 2026 vs 2022-25
mm = pd.read_csv("data/processed/gold_monthly.csv", index_col=0); mm.index = pd.PeriodIndex(mm.index, freq="M")
st = pd.read_csv("side_paths/outputs/stage2d/states_monthly.csv", index_col=0); st.index = pd.PeriodIndex(st.index, freq="M")
cb = mm.S_cb_tonnes.where(~(mm.F_cb_lumpy.astype(bool) | mm.F_cb_incomplete.astype(bool)))
ind = pd.DataFrame({"Central banks, IMF reported (t/month)": cb, "Central bank buying mode (share of months)": st.S4_cb_buying_mode,
                    "Asian ETF flow (t/month)": mm.S_etf_asia_flow_t, "Western ETF flow (t/month)": mm.S_etf_north_flow_t + mm.S_etf_europe_flow_t,
                    "China premium (% of price)": mm.N8_china_prem, "Futures positioning (net % of OI)": st.mm_net_pct_oi})
B = pd.DataFrame({"2010-21": ind.loc["2010":"2021"].mean(), "2022-25": ind.loc["2022":"2025"].mean(),
                  "2026 Jan-Oct": ind.loc["2026-01":"2026-10"].mean(),
                  "2026 months with data": ind.loc["2026-01":"2026-10"].notna().sum()}).round(2)
B.to_csv(f"{OUT}/test3_buyers_2026.csv")
ind.loc["2025-01":"2026-10"].round(2).to_csv(f"{OUT}/test3_buyers_monthly_2025_26.csv")

# ---------------- chart
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), dpi=200)
x = RO.index.to_timestamp()
for ax, v, col, ttl in [(axs[0], "ry_per_25bp", "#2a78d6", "Real yield: % gold move per +25 bp in a month"),
                        (axs[1], "usd_per_1.5pct", "#eb6834", "Dollar: % gold move per +1.5% in a month")]:
    se = "ry_se" if v.startswith("ry") else "usd_se"
    ax.fill_between(x, RO[v] - 1.96 * RO[se], RO[v] + 1.96 * RO[se], color=col, alpha=0.15, lw=0)
    ax.plot(x, RO[v], color=col, lw=2); ax.axhline(0, color="#999", lw=0.8)
    ax.axvline(pd.Timestamp("2022-01-01"), color="#1f1f1e", ls="--", lw=1); ax.axvline(pd.Timestamp("2026-01-01"), color="#8a8984", ls=":", lw=1.2)
    ax.set_title(ttl + " (24-month window)", loc="left", fontsize=10, fontweight="bold")
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
fig.text(0.01, -0.02, "Month-end data. Dashed: 2022 break. Dotted: Jan 2026. Window end date on the x-axis; shaded = 95% HAC range.", fontsize=8, color="#555")
fig.tight_layout(); fig.savefig(f"{OUT}/rolling24_through_2026.png", bbox_inches="tight", facecolor="white")

pd.set_option("display.width", 220)
print(t1.to_string(index=False)); print("\n2022 rules breaking (p<0.05):", breaking, "| CUSUM crosses 5% bound:", cross)
print("CUSUM last 12:", cus.tail(12).round(2).to_dict()); print(f"bounds at end: {lo[-1]:.2f} {hi[-1]:.2f}")
print(RO.loc[pd.Period("2025-06", freq="M"):].round(2).to_string()); print(B.to_string())
pd.Series({"breaking_p<0.05": breaking, "joint_p": round(float(w.pvalue), 4), "cusum_crosses": cross}).to_csv(f"{OUT}/result.csv")
