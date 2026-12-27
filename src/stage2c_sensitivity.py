"""
Stage 2 Part C (Amendment 3, docs/preregistration.md section 14): how does each buyer react to price? Tests H5.
Run from project root (after stage2b):  python src/stage2c_sensitivity.py
Model per buyer: excess demand = a + b1*gold return + b2*drawdown, with regime-2 (from 2022) shifts on a, b1, b2. HAC errors.
  Quarterly: 5 WGC buyer groups, excess = tonnes minus previous-4-quarter mean; drawdown from the 4-quarter high.
  Monthly:   central banks (IMF; lumpy/incomplete months excluded), Western and Asian ETFs (excess = tonnes minus
             previous-12-month mean), CFTC positioning change, China premium change; drawdown from the 12-month high.
H5 supported if any regime shift in b1 or b2 is significant at 5%. Outputs: outputs/stage2c/
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "outputs/stage2c"; os.makedirs(OUT, exist_ok=True)
hac = lambda T: int(np.floor(4 * (T / 100) ** (2 / 9)))

# ---------------- quarterly data (from Part B)
q = pd.read_csv("outputs/stage2b/quarterly_data.csv", index_col=0); q.index = pd.PeriodIndex(q.index, freq="Q")
q["dd"] = 100 * (q.price / q.price.rolling(4, min_periods=4).max() - 1)
q["post"] = (q.index >= pd.Period("2022Q1", freq="Q")).astype(float)
for c in ["etf_west", "etf_asia", "bar_coin", "cb", "jewellery"]:
    q[c] = q[c] * 100                                                   # back to tonnes
QB = {"etf_west": "Western ETFs (t)", "etf_asia": "Asian ETFs (t)", "bar_coin": "Bar & coin (t)",
      "cb": "Central banks, WGC (t)", "jewellery": "Jewellery (t)"}

# ---------------- monthly data
m = pd.read_csv("data/processed/gold_monthly.csv", index_col=0); m.index = pd.PeriodIndex(m.index, freq="M")
m["dd"] = 100 * (m.lvl_gold / m.lvl_gold.rolling(12, min_periods=12).max() - 1)
m["post"] = (m.index >= pd.Period("2022-01", freq="M")).astype(float)
excess12 = lambda s: s - s.shift(1).rolling(12, min_periods=9).mean()
cb = m.S_cb_tonnes.where(~(m.F_cb_lumpy.astype(bool) | m.F_cb_incomplete.astype(bool)))
m["cb_x"] = excess12(cb)
m["etf_west_x"] = excess12(m.S_etf_north_flow_t + m.S_etf_europe_flow_t)
m["etf_asia_x"] = excess12(m.S_etf_asia_flow_t)
MB = {"cb_x": "Central banks, IMF (t)", "etf_west_x": "Western ETFs (t)", "etf_asia_x": "Asian ETFs (t)",
      "X3_cftc_change": "Futures positioning (pp of open interest)", "N9_china_prem_chg": "China premium (pp)"}


def run(df, y, freq):
    d = df.dropna(subset=[y, "gold_ret", "dd"]).copy()
    d = d[d.index.year >= 2010]
    X = pd.DataFrame({"ret": d.gold_ret, "dd": d.dd, "post": d.post, "ret_x_post": d.gold_ret * d.post, "dd_x_post": d.dd * d.post})
    r = sm.OLS(d[y], sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": hac(len(d))})
    V = r.cov_params(); b = r.params
    def eff(w):                                     # effect of a 5% fall: -5 * (w . b), with its HAC s.e.
        w = pd.Series(w).reindex(b.index).fillna(0)
        return -5 * float(w @ b), 5 * float(np.sqrt(w @ V @ w))
    out = []
    for reg, wr, wd in [("2010-21", {"ret": 1}, {"dd": 1}), ("2022-26", {"ret": 1, "ret_x_post": 1}, {"dd": 1, "dd_x_post": 1})]:
        e1, s1 = eff(wr); e2, s2 = eff(wd); e3, s3 = eff({**wr, **wd})
        out.append({"regime": reg, "n": int((d.post == (reg == "2022-26")).sum()),
                    "per_5pct_fall_this_period": round(e1, 2), "se1": round(s1, 2),
                    "per_5pct_deeper_below_high": round(e2, 2), "se2": round(s2, 2),
                    "per_5pct_fall_from_high_total": round(e3, 2), "se_total": round(s3, 2)})
    wald = r.wald_test("ret_x_post = 0, dd_x_post = 0", scalar=True)
    tests = {"p_shift_return": round(r.pvalues["ret_x_post"], 4), "p_shift_drawdown": round(r.pvalues["dd_x_post"], 4),
             "p_shift_joint": round(float(wald.pvalue), 4), "mean_excess_2010_21": round(d.loc[d.post == 0, y].mean(), 2),
             "mean_excess_2022_26": round(d.loc[d.post == 1, y].mean(), 2)}
    return out, tests


rows = []
for freq, df, B in [("quarterly", q, QB), ("monthly", m, MB)]:
    for y, lab in B.items():
        out, t = run(df, y, freq)
        for o in out:
            rows.append({"frequency": freq, "buyer": lab, **o, **t})
R = pd.DataFrame(rows)
R.to_csv(f"{OUT}/price_sensitivity.csv", index=False)
H5 = bool(((R.p_shift_return < 0.05) | (R.p_shift_drawdown < 0.05)).any())

# ---------------- chart: quarterly buyers, extra tonnes bought when gold falls 5% from its high, before vs after
P = R[R.frequency == "quarterly"]
labs = list(QB.values()); y0 = np.arange(len(labs))
fig, ax = plt.subplots(figsize=(10, 4.8), dpi=200)
for k, (reg, col) in enumerate([("2010-21", "#8a8984"), ("2022-26", "#eb6834")]):
    s = P[P.regime == reg].set_index("buyer").loc[labs]
    yy = y0 + (0.18 if k == 0 else -0.18)
    ax.barh(yy, s.per_5pct_fall_from_high_total, height=0.34, color=col, label=reg)
    ax.errorbar(s.per_5pct_fall_from_high_total, yy, xerr=1.96 * s.se_total, fmt="none", ecolor="#1f1f1e", lw=0.9, capsize=2)
ax.set_yticks(y0); ax.set_yticklabels([l.replace(" (t)", "") for l in labs]); ax.invert_yaxis()
ax.axvline(0, color="#999", lw=0.8)
ax.set_xlabel("extra tonnes bought in the quarter (vs own recent average) when gold falls 5% from its high")
ax.set_title("How each buyer reacts to a 5% fall in gold: before vs after 2022", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=9, loc="lower right")
for s_ in ["top", "right"]: ax.spines[s_].set_visible(False)
fig.text(0.01, -0.03, "Right of zero = buys more on a fall (dip buyer); left = buys less / sells (chases price). Bars: 95% HAC intervals. Quarterly WGC data, 2011–2026Q3.",
         fontsize=8, color="#555")
fig.savefig(f"{OUT}/buyer_reaction_to_5pct_fall.png", bbox_inches="tight", facecolor="white")

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(R.drop(columns=["se1", "se2"]).to_string(index=False)); print("\nH5 supported:", H5)
pd.Series({"H5_supported": H5}).to_csv(f"{OUT}/h5_result.csv")
