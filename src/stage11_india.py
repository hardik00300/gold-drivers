"""
Stage 11 (Amendment 12, docs/preregistration.md section 23): India. Tests H4.
Run from project root:  python src/stage11_india.py
Outputs: outputs/stage11/
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW, OUT = "data/raw", "outputs/stage11"; os.makedirs(OUT, exist_ok=True)
OZ10 = 10 / 31.1034768                                      # troy oz in 10 g
hac = lambda n: int(np.floor(4 * (n / 100) ** (2 / 9)))
rd = lambda f, c: pd.read_csv(f"{RAW}/{f}", na_values=".", parse_dates=["date"]).set_index("date")[c].astype(float).dropna().sort_index()

r = pd.read_csv(f"{RAW}/rbi_mumbai_london.csv"); r.index = pd.PeriodIndex(r.month, freq="M")
fx = rd("fred_DEXINUS.csv", "DEXINUS"); fxm = fx.groupby(fx.index.to_period("M")).mean()
M = pd.DataFrame(index=pd.period_range("2009-11", "2026-11", freq="M"))
M["mumbai"], M["london"], M["fx"] = r.mumbai_inr_10g, r.rbi_london_usd_oz, fxm
M["world_inr"] = M.london * M.fx * OZ10
M["prem"] = 100 * (M.mumbai / M.world_inr - 1)

# ---------------- duty, day-weighted per month (flat-rupee duty before 2012 turned into % of the world price)
du = pd.read_csv(f"{RAW}/manual_india_gold_duty.csv", parse_dates=["from"])
days = pd.date_range("2009-11-01", "2026-11-30")
duty_d = pd.Series(np.nan, index=days)
for _, e in du.iterrows():
    v = e.duty_pct if pd.notna(e.duty_pct) else np.nan
    if pd.isna(v):
        v = 100 * e.duty_inr_per_10g / M.world_inr.reindex(duty_d[e["from"]:].index.to_period("M")).values
    duty_d.loc[max(e["from"], days[0]):] = v if np.isscalar(v) else v[-len(duty_d.loc[max(e["from"], days[0]):]):]
M["duty"] = duty_d.groupby(duty_d.index.to_period("M")).mean()

DIW = "2009-10 2010-11 2011-10 2012-11 2013-11 2014-10 2015-11 2016-10 2017-10 2018-11 2019-10 2020-11 2021-11 2022-10 2023-11 2024-10 2025-10 2026-11".split()
AKT = "2010-05 2011-05 2012-04 2013-05 2014-05 2015-04 2016-05 2017-04 2018-04 2019-05 2020-04 2021-05 2022-05 2023-04 2024-05 2025-04 2026-04".split()
M["diwali"] = M.index.astype(str).isin(DIW).astype(float); M["akshaya"] = M.index.astype(str).isin(AKT).astype(float)

L = lambda s: 100 * np.log(s)
M["r_mumbai"], M["r_world"], M["r_fx"] = L(M.mumbai).diff(), L(M.london).diff(), L(M.fx).diff()
M["r_duty"] = L(1 + M.duty / 100).diff()
M["dev"] = M.r_mumbai - M.r_world - M.r_fx
M.round(4).to_csv(f"{OUT}/india_monthly.csv")

# ================= 11A
XS = ["r_duty", "r_fx", "diwali", "akshaya", "r_world"]
D = M.dropna(subset=["dev"] + XS)
fit = lambda d, xs: sm.OLS(d.dev, sm.add_constant(d[xs])).fit(cov_type="HAC", cov_kwds={"maxlags": hac(len(d))})
m = fit(D, XS)
A = pd.DataFrame({"coef": m.params, "p": m.pvalues}).round(4)
j_all = float(m.wald_test("r_duty = 0, r_fx = 0, diwali = 0, akshaya = 0", scalar=True).pvalue)
j_nod = float(m.wald_test("r_fx = 0, diwali = 0, akshaya = 0", scalar=True).pvalue)
tr, te = D[:"2019-12"], D["2020-01":]
def oos(xs):
    b = fit(tr, xs).params; p = b["const"] + te[xs] @ b[xs]
    return 1 - ((te.dev - p) ** 2).sum() / ((te.dev - tr.dev.mean()) ** 2).sum()
lv = M.dropna(subset=["prem", "duty"]); ml = sm.OLS(lv.prem, sm.add_constant(lv.duty)).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
tot = M.dropna(subset=["r_mumbai", "r_world", "r_fx"])
S = {"months": len(D), "R2": m.rsquared, "R2_duty_only": fit(D, ["r_duty"]).rsquared, "joint_p_all_India_vars": j_all, "joint_p_without_duty": j_nod,
     "oos_R2_full": oos(XS), "oos_R2_duty_only": oos(["r_duty"]), "test_months": len(te),
     "level_passthrough_per_1pt_duty": ml.params.duty, "level_passthrough_se": ml.bse.duty, "level_const": ml.params.const, "level_R2": ml.rsquared,
     "min_premium": M.prem.min(), "share_var_Mumbai_from_world_usd": tot.r_mumbai.corr(tot.r_world) ** 2,
     "share_var_world_plus_rupee": tot.r_mumbai.corr(tot.r_world + tot.r_fx) ** 2, "corr_world_usd_vs_rupee": tot.r_world.corr(tot.r_fx),
     "vol_usd": tot.r_world.std(), "vol_inr": tot.r_mumbai.std()}
S["H4_supported"] = bool(j_all < 0.05 and S["oos_R2_full"] > 0)
A.to_csv(f"{OUT}/A_h4_coefficients.csv"); pd.Series(S).to_csv(f"{OUT}/A_h4_summary.csv")
print("11A\n", A, "\n"); print(pd.Series(S).to_string())
print("premium by duty:\n", M.dropna(subset=["prem"]).groupby(M.duty.round(1)).prem.agg(["size", "mean", "min", "max"]).query("size>=3").round(2))

# ================= 11B
w = pd.read_excel(f"{RAW}/manual_wgc_local_premiums.xlsx", sheet_name="Indian premiums-discounts", header=None).iloc[5:, :2].dropna()
wp = pd.Series(pd.to_numeric(w[1]).values, index=pd.to_datetime(w[0])).sort_index()
g = rd("yahoo_gold_futures_long.csv", "close").reindex(wp.index.union(rd("yahoo_gold_futures_long.csv", "close").index)).ffill().reindex(wp.index)
dd = pd.Series(np.where(duty_d.reindex(wp.index).notna(), duty_d.reindex(wp.index), np.nan), index=wp.index).ffill() / 100
p = wp / (g * (1 + dd))                                     # share of landed price
EV = [("2013-01-21", .04, .06), ("2013-06-05", .06, .08), ("2013-08-13", .08, .10), ("2019-07-05", .10, .125), ("2021-02-02", .125, .1075),
      ("2022-07-01", .1075, .15), ("2024-07-24", .15, .06), ("2026-05-13", .06, .15)]
rows, paths = [], {}
for d, d0, d1 in EV:
    i = p.index.searchsorted(pd.Timestamp(d)); p0 = p.iloc[i - 20:i].mean()
    pt = ((1 + d1) * (1 + p.iloc[i:i + 131].rolling(5, min_periods=3).mean()) - (1 + d0) * (1 + p0)) / (d1 - d0)
    pt.index = range(len(pt)); paths[d] = 100 * pt
    sd = p.iloc[i - 120:i].std()                            # normal noise in the premium
    q = lambda h: round(100 * pt.get(h, np.nan))
    rows.append({"date": d, "duty_from_pct": 100 * d0, "duty_to_pct": 100 * d1, "type": "hike" if d1 > d0 else "cut", "prem_before_pct": round(100 * p0, 2),
                 "extreme_prem_60d_pct": round(100 * (p.iloc[i:i + 60].min() if d1 > d0 else p.iloc[i:i + 60].max()), 2),
                 **{f"passthrough_{h}d_pct": q(h) if h in pt.index and pd.notna(pt.get(h)) else np.nan for h in (5, 20, 60, 120)}, "noise_pct_points": round(100 * 5 ** -.5 * sd / abs(d1 - d0))})
B = pd.DataFrame(rows); B.to_csv(f"{OUT}/B_duty_passthrough.csv", index=False)
big = B[B.date != "2013-08-13"]
print("\n11B\n", B.to_string(index=False)); print(big.groupby("type")[[c for c in B if c.startswith("pass")]].mean().round(0))
h = [d for d, a, b in EV if abs(b - a) >= .04]
fig, ax = plt.subplots(figsize=(10, 4.8), dpi=200)
for d, c, lb in zip(h, ["#8a8984", "#2a78d6", "#eb6834"], ["Jul 2022: 10.75% → 15%", "Jul 2024: 15% → 6% (cut)", "May 2026: 6% → 15%"]):
    ax.plot(paths[d].index, paths[d].values, color=c, lw=1.9, label=lb)
ax.axhline(100, color="#1f1f1e", ls="--", lw=.9); ax.text(0, 102, "fully passed on", ha="left", fontsize=8)
ax.set_xlabel("trading days after the duty change"); ax.set_ylabel("% of the duty change in the Indian price"); ax.set_ylim(0, 130)
ax.set_title("How fast a duty change reaches the Indian gold price", loc="left", fontsize=11, fontweight="bold"); ax.legend(frameon=False, fontsize=8.5, loc="lower right")
for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
fig.savefig(f"{OUT}/duty_passthrough.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

# ================= 11C
F = M.copy(); 
def split(a, b):
    x = lambda s: L(F.at[pd.Period(b, "M"), s]) - L(F.at[pd.Period(a, "M"), s])
    dut = L(1 + F.at[pd.Period(b, "M"), "duty"] / 100) - L(1 + F.at[pd.Period(a, "M"), "duty"] / 100)
    t = x("mumbai"); return {"from": a, "to": b, "rupee_gold": t, "world_gold_usd": x("london"), "rupee_fall": x("fx"), "duty": dut, "leftover": t - x("london") - x("fx") - dut}
C = [split(f"{y-1}-12", f"{y}-12") for y in range(2010, 2026) if y not in (2013, 2014)]
C += [split("2012-12", "2014-12"), split("2025-12", "2026-04"), split("2009-12", "2021-12"), split("2021-12", "2026-04"), split("2009-12", "2026-04")]
C = pd.DataFrame(C).round(1); C.to_csv(f"{OUT}/C_return_split.csv", index=False); print("\n11C\n", C.to_string(index=False))

# ================= 11D
pm = 100 * p.groupby(p.index.to_period("M")).mean(); gm = g.groupby(g.index.to_period("M")).mean()
X = pd.DataFrame({"prem": pm, "ret3": L(gm * fxm.reindex(gm.index)).diff(3)}); X["diwali"], X["akshaya"] = M.diwali, M.akshaya
bad = set(pd.period_range("2013-08", "2014-11", freq="M"))
for d, *_ in EV: bad |= set(pd.period_range(pd.Period(d[:7], "M"), periods=7, freq="M"))
X = X[~X.index.isin(bad)].dropna(); X.to_csv(f"{OUT}/D_local_premium_monthly.csv")
md = sm.OLS(X.prem, sm.add_constant(X[["ret3", "diwali", "akshaya"]])).fit(cov_type="HAC", cov_kwds={"maxlags": hac(len(X))})
DD = pd.DataFrame({"coef": md.params, "p": md.pvalues}).round(4); DD.to_csv(f"{OUT}/D_local_demand.csv"); print("\n11D n", len(X), "R2", round(md.rsquared, 3), "\n", DD)
print(p.loc["2026-05-01":"2026-05-29"].mul(100).round(2).to_string()); print((100*pm.tail(7)/100).round(2).to_string())
