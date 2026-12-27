"""
Stage 2 robustness checks (Amendment 4, docs/preregistration.md section 15).
Run from project root (after stage2b):  python src/stage2_checks.py
  A: who moves first (lead-lag, monthly, month-end design)
  B: central bank data sources (WGC total vs IMF reported vs unreported), Part C model on each
  D: event study (daily gold futures, abnormal returns vs real yield + dollar)
Outputs: outputs/stage2_checks/
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW, OUT = "data/raw", "outputs/stage2_checks"; os.makedirs(OUT, exist_ok=True)
hac = lambda T: int(np.floor(4 * (T / 100) ** (2 / 9)))
R2M = pd.Period("2022-01", freq="M")

# =============== A: lead-lag
m = pd.read_csv("data/processed/gold_monthend.csv", index_col=0); m.index = pd.PeriodIndex(m.index, freq="M")
cbm = m.S_cb_tonnes.where(~(m.F_cb_lumpy.astype(bool) | m.F_cb_incomplete.astype(bool)))
SER = {"Western ETFs (t)": m.S_etf_north_flow_t + m.S_etf_europe_flow_t, "Asian ETFs (t)": m.S_etf_asia_flow_t,
       "Central banks, IMF (t)": cbm, "Futures positioning (pp OI)": m.X3_cftc_change, "China premium (pp)": m.N9_china_prem_chg}
r = m.gold_ret
rowsA = []
for name, f in SER.items():
    df = pd.DataFrame({"f": f, "r": r})
    for k in (1, 2, 3):
        df[f"r_l{k}"] = r.shift(k); df[f"f_l{k}"] = f.shift(k)
    df["r_l0"] = r; df["r_lead"] = r.shift(-1)
    for reg, sub in [("2010-21", df[(df.index >= pd.Period("2010-04", freq="M")) & (df.index < R2M)]), ("2022-26", df[df.index >= R2M])]:
        # chasing: flow on past returns
        c = sub.dropna(subset=["f", "r_l1", "r_l2", "r_l3", "f_l1", "f_l2", "f_l3"])
        mc = sm.OLS(c.f, sm.add_constant(c[["r_l1", "r_l2", "r_l3", "f_l1", "f_l2", "f_l3"]])).fit(cov_type="HAC", cov_kwds={"maxlags": hac(len(c))})
        w = pd.Series(0.0, index=mc.params.index); w[["r_l1", "r_l2", "r_l3"]] = 1
        chase = 5 * float(w @ mc.params); chase_p = float(mc.wald_test("r_l1 = 0, r_l2 = 0, r_l3 = 0", scalar=True).pvalue)
        # leading: next-month return on flow today (per 1 SD of flow)
        l = sub.dropna(subset=["r_lead", "f", "r_l0", "r_l1", "r_l2"])
        sd = l.f.std()
        ml = sm.OLS(l.r_lead, sm.add_constant(pd.DataFrame({"f_sd": l.f / sd, "r0": l.r_l0, "r1": l.r_l1, "r2": l.r_l2}))).fit(
            cov_type="HAC", cov_kwds={"maxlags": hac(len(l))})
        rowsA.append({"series": name, "regime": reg, "n": len(c),
                      "flow_response_to_5pct_rise_past_3m": round(chase, 2), "chasing_p": round(chase_p, 4),
                      "next_month_gold_ret_per_1sd_flow_pct": round(ml.params.f_sd, 3), "leading_p": round(ml.pvalues.f_sd, 4),
                      "chases": chase_p < 0.05, "leads": ml.pvalues.f_sd < 0.05})
A = pd.DataFrame(rowsA); A.to_csv(f"{OUT}/A_lead_lag.csv", index=False)

# =============== B: central bank sources, quarterly
q = pd.read_csv("outputs/stage2b/quarterly_data.csv", index_col=0); q.index = pd.PeriodIndex(q.index, freq="Q")
q["dd"] = 100 * (q.price / q.price.rolling(4, min_periods=4).max() - 1)
mm = pd.read_csv("data/processed/gold_monthly.csv", index_col=0); mm.index = pd.PeriodIndex(mm.index, freq="M")
cb_ok = mm.S_cb_tonnes.where(~(mm.F_cb_lumpy.astype(bool) | mm.F_cb_incomplete.astype(bool)))
imf_q = cb_ok.groupby(cb_ok.index.asfreq("Q")).sum(min_count=3)
src = pd.DataFrame({"WGC total": q.lvl_cb, "IMF reported": imf_q.reindex(q.index)})
src["Unreported (WGC minus IMF)"] = src["WGC total"] - src["IMF reported"]
src.round(1).to_csv(f"{OUT}/B_cb_sources_quarterly.csv")
rowsB = []
for name in src:
    x = src[name] - src[name].shift(1).rolling(4, min_periods=4).mean()
    d = pd.DataFrame({"y": x, "ret": q.gold_ret, "dd": q.dd}).dropna(); d = d[d.index.year >= 2011]
    d["post"] = (d.index >= pd.Period("2022Q1", freq="Q")).astype(float)
    X = pd.DataFrame({"ret": d.ret, "dd": d.dd, "post": d.post, "ret_x_post": d.ret * d.post, "dd_x_post": d.dd * d.post})
    res = sm.OLS(d.y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": hac(len(d))})
    b, V = res.params, res.cov_params()
    for reg, w in [("2010-21", {"ret": 1, "dd": 1}), ("2022-26", {"ret": 1, "dd": 1, "ret_x_post": 1, "dd_x_post": 1})]:
        wv = pd.Series(w).reindex(b.index).fillna(0); e = -5 * float(wv @ b); se = 5 * float(np.sqrt(wv @ V @ wv))
        rowsB.append({"source": name, "regime": reg, "quarters": int((d.post == (reg == "2022-26")).sum()),
                      "avg_tonnes_per_quarter": round(src.loc[d.index[d.post == (reg == "2022-26")], name].mean(), 0),
                      "extra_t_per_5pct_fall_from_high": round(e, 1), "se": round(se, 1), "p_effect": round(2 * (1 - __import__("scipy").stats.norm.cdf(abs(e / se))), 4),
                      "p_shift_joint": round(float(res.wald_test("ret_x_post = 0, dd_x_post = 0", scalar=True).pvalue), 4)})
B = pd.DataFrame(rowsB); B.to_csv(f"{OUT}/B_cb_sources_sensitivity.csv", index=False)
share_unrep = (src["Unreported (WGC minus IMF)"] / src["WGC total"]).groupby(src.index < pd.Period("2022Q1", freq="Q")).mean()

# =============== D: event study
def daily(f, c):
    s = pd.read_csv(f"{RAW}/{f}", na_values=".", parse_dates=["date"]).set_index("date")[c].astype(float)
    return s
gold = daily("yahoo_gold_futures.csv", "close")
ry, usd = daily("fred_DFII10.csv", "DFII10"), daily("fred_DTWEXBGS.csv", "DTWEXBGS")
dd_ = pd.DataFrame({"g": 100 * np.log(gold).diff(), "ry": 100 * ry.diff(), "usd": 100 * np.log(usd).diff()})
dd_ = dd_.dropna(subset=["g"]); dd_[["ry", "usd"]] = dd_[["ry", "usd"]].fillna(0.0)
EVENTS = [("2021-08-17", "US freezes Afghan central bank reserves", +1),
          ("2022-02-28", "Bank of Russia reserves frozen", +1),
          ("2022-12-07", "PBoC reports first gold purchase since 2019", +1),
          ("2024-06-07", "PBoC reports pause in gold buying", -1),
          ("2024-12-09", "PBoC reports resumed buying", +1),
          ("2025-02-07", "China lets insurers buy gold", +1)]
rowsD, paths = [], {}
for date, label, sign in EVENTS:
    i0 = dd_.index.searchsorted(pd.Timestamp(date))
    est = dd_.iloc[i0 - 260:i0 - 10]
    mdl = sm.OLS(est.g, sm.add_constant(est[["ry", "usd"]])).fit(); sig = np.sqrt(mdl.scale)
    win = dd_.iloc[i0 - 5:i0 + 21]
    ar = win.g - mdl.predict(sm.add_constant(win[["ry", "usd"]], has_constant="add"))
    rel = np.arange(-5, -5 + len(ar)); ar.index = rel
    paths[label] = ar.loc[0:].cumsum()
    row = {"day0": dd_.index[i0].date(), "event": label, "expected_sign": "+" if sign > 0 else "-"}
    for L in (1, 5, 20):
        car = ar.loc[0:L].sum(); n = L + 1
        row[f"CAR_0_{L}_pct"] = round(car, 2); row[f"t_0_{L}"] = round(car / (sig * np.sqrt(n)), 2)
    row["raw_gold_0_5_pct"] = round(win.g.iloc[5:11].sum(), 2)
    rowsD.append(row)
Dd = pd.DataFrame(rowsD); Dd.to_csv(f"{OUT}/D_event_study.csv", index=False)

fig, ax = plt.subplots(figsize=(10, 5), dpi=200)
cols = ["#8a8984", "#2a78d6", "#eb6834", "#c9a227", "#1baf7a", "#8e5cd9"]
for (lab, p), c in zip(paths.items(), cols):
    ax.plot(p.index, p.values, color=c, lw=2, label=lab)
ax.axhline(0, color="#999", lw=0.8); ax.set_xticks(range(0, 21, 5))
ax.set_xlabel("trading days after the event"); ax.set_ylabel("cumulative abnormal gold return, %")
ax.set_title("Gold after key reserve and central bank events (beyond what rates and the dollar explain)", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=8, loc="upper left")
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.savefig(f"{OUT}/D_event_paths.png", bbox_inches="tight", facecolor="white")

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("A: lead-lag"); print(A.to_string(index=False))
print("\nB: central bank sources"); print(B.to_string(index=False)); print("unreported share (True=pre-2022):", share_unrep.round(2).to_dict())
print("\nD: events"); print(Dd.to_string(index=False))
