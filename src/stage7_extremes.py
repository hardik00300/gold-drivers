"""
Stage 7 (Amendment 7, docs/preregistration.md section 18): running floor and ceiling, and fingerprints of extreme moves.
Run from project root:  python src/stage7_extremes.py     (needs the *_long.csv files from get_data.py)
Gold = COMEX futures month-end close, Aug 2000 onward. Tests end Oct 2026; latest reading at end-Nov 2026.
7A: running record floor/ceiling (1 and 12 months), running 5th/95th percentiles, volatility-scaled version; breach tests.
7B: factor fingerprints of the 10 worst/best months and 5 worst/best 12-month periods; zone score; expanding
    confirmatory-signal test from Jan 2010 (AUC, block bootstrap); matched vs unmatched extremes; latest reading.
Outputs: outputs/stage7/
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW, OUT = "data/raw", os.environ.get("GOLD_STAGE7_OUT", "outputs/stage7"); os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(18)
NOW = pd.Period(os.environ.get("GOLD_NOW", "2026-11"), "M"); TEST_END = NOW - 1      # defaults = the original Stage 7 run
rd = lambda f, c="close": pd.read_csv(f"{RAW}/{f}", na_values=".", parse_dates=["date"]).set_index("date")[c].astype(float).dropna().sort_index()
mlast = lambda s: s.groupby(s.index.to_period("M")).last()

# ---------------- gold
g = rd("yahoo_gold_futures_long.csv")
me = mlast(g).loc[:NOW]
r1 = 100 * (me / me.shift(1) - 1)
r12 = 100 * (me / me.shift(12) - 1)
dl = np.log(g).diff()
vol = pd.Series({p: dl[(dl.index > (p - 3).to_timestamp(how="end")) & (dl.index <= p.to_timestamp(how="end"))].std() * np.sqrt(21) * 100
                 for p in me.index})                                  # % per month, last 3 months of daily returns

# ================= 7A: running bounds
rows = []
for t in me.index:
    if t < pd.Period("2001-09", "M"): continue
    h1 = r1.loc[:t].dropna(); h12 = r12.loc[:t].dropna()
    z = (r1 / vol.shift(1)).loc[:t].dropna()
    row = {"month": t, "price": me[t], "vol_now": vol[t],
           "floor1": h1.min(), "ceil1": h1.max(), "p5_1": h1.quantile(.05), "p95_1": h1.quantile(.95),
           "vfloor1": z.min() * vol[t], "vceil1": z.max() * vol[t], "vp5_1": z.quantile(.05) * vol[t], "vp95_1": z.quantile(.95) * vol[t],
           "next1": r1.shift(-1).get(t, np.nan)}
    if len(h12):
        z12 = (r12 / (vol.shift(12) * np.sqrt(12))).loc[:t].dropna()
        row |= {"floor12": h12.min(), "ceil12": h12.max(), "p5_12": h12.quantile(.05), "p95_12": h12.quantile(.95),
                "vfloor12": z12.min() * vol[t] * np.sqrt(12) if len(z12) else np.nan,
                "vceil12": z12.max() * vol[t] * np.sqrt(12) if len(z12) else np.nan,
                "next12": r12.shift(-12).get(t, np.nan)}
    rows.append(row)
B = pd.DataFrame(rows).set_index("month")
B.round(3).to_csv(f"{OUT}/running_bounds.csv")

T = B.loc["2005-08":TEST_END]
def breach(lo, hi, nxt):
    d = T.dropna(subset=[lo, hi, nxt])
    return {"months": len(d), "broke_floor": int((d[nxt] < d[lo]).sum()), "broke_ceiling": int((d[nxt] > d[hi]).sum()),
            "broke_floor_pct": round(100 * (d[nxt] < d[lo]).mean(), 1), "broke_ceiling_pct": round(100 * (d[nxt] > d[hi]).mean(), 1),
            "avg_floor": round(d[lo].mean(), 1), "avg_ceiling": round(d[hi].mean(), 1), "avg_band_width": round((d[hi] - d[lo]).mean(), 1),
            "floor_broken_in": ", ".join(str(x) for x in d.index[d[nxt] < d[lo]] + (1 if "1" in nxt else 12)),
            "ceiling_broken_in": ", ".join(str(x) for x in d.index[d[nxt] > d[hi]] + (1 if "1" in nxt else 12))}
BT = pd.DataFrame({
    "1m record (plain)": breach("floor1", "ceil1", "next1"), "1m record (vol-scaled)": breach("vfloor1", "vceil1", "next1"),
    "1m 1-in-20 (plain)": breach("p5_1", "p95_1", "next1"), "1m 1-in-20 (vol-scaled)": breach("vp5_1", "vp95_1", "next1"),
    "12m record (plain)": breach("floor12", "ceil12", "next12"), "12m record (vol-scaled)": breach("vfloor12", "vceil12", "next12"),
    "12m 1-in-20 (plain)": breach("p5_12", "p95_12", "next12")}).T
BT.to_csv(f"{OUT}/bounds_breach_test.csv")
def keep_vol(plain, scaled):
    p, s = BT.loc[plain], BT.loc[scaled]
    return bool((s.broke_floor + s.broke_ceiling <= p.broke_floor + p.broke_ceiling) and (s.avg_band_width < p.avg_band_width))
VOL_KEEP = {"1m record": keep_vol("1m record (plain)", "1m record (vol-scaled)"),
            "1m 1-in-20": keep_vol("1m 1-in-20 (plain)", "1m 1-in-20 (vol-scaled)"),
            "12m record": keep_vol("12m record (plain)", "12m record (vol-scaled)")}

# ================= 7B: factors at month end
F = pd.DataFrame(index=me.index)
ry = mlast(rd("fred_DFII10_long.csv", "DFII10"))
F["F1 real yield 3m change (bp)"] = 100 * ry.diff(3)
F["F2 real yield level (%)"] = ry
old, new = mlast(rd("fred_DTWEXB_long.csv", "DTWEXB")), mlast(rd("fred_DTWEXBGS_long.csv", "DTWEXBGS"))
dret = pd.concat([np.log(old).diff().loc[:"2006-01"], np.log(new).diff().loc["2006-02":]])   # spliced dollar returns
F["F3 dollar 3m change (%)"] = 100 * dret.rolling(3).sum()
F["F4 VIX"] = mlast(rd("fred_VIXCLS_long.csv", "VIXCLS"))
F["F5 gold stretch vs 12m avg (%)"] = 100 * (me / me.rolling(12).mean() - 1)
F["F6 gold 3m return (%)"] = 100 * (me / me.shift(3) - 1)
F["F7 gold volatility 3m (%/month)"] = vol
c = pd.read_csv(f"{RAW}/cftc_cot_gold_weekly.csv", parse_dates=["date"]).set_index("date").sort_index()
mm = mlast(100 * (c.M_Money_Positions_Long_All - c.M_Money_Positions_Short_All) / c.Open_Interest_All)
F["F8 positioning pct of 3y"] = mm.rolling(37, min_periods=30).apply(lambda x: 100 * (x[:-1] < x[-1]).mean(), raw=True)
e = pd.read_excel(f"{RAW}/manual_wgc_etf_holdings.xlsx", sheet_name="Holdings by month", header=None)
region = e.iloc[3, 5:]; body = e.iloc[6:]; body = body[pd.to_datetime(body[0], errors="coerce").notna()]
funds = body.iloc[:, 5:].apply(pd.to_numeric, errors="coerce"); funds.columns = region.values
reg = funds.T.groupby(level=0).sum(min_count=1).T; reg.index = pd.to_datetime(body[0]).dt.to_period("M")
F["F9 Western ETF 3m flow (t)"] = (reg["North America"] + reg["Europe"]).diff(3)
x = pd.read_excel(f"{RAW}/manual_wgc_central_banks.xlsx", sheet_name="Monthly", header=None); x = x.loc[:, x.iloc[0].notna()]
cbt = x.iloc[1:].set_index(0).iloc[:, 1:]; cbt.columns = pd.to_datetime(x.iloc[0, 2:].values).to_period("M")
cbt = cbt.apply(pd.to_numeric, errors="coerce").drop(index=["Turkey*"], errors="ignore")
cb, rep = cbt.sum(min_count=1), cbt.notna().sum()
zc = (cb - cb.median()) / (cb.quantile(.75) - cb.quantile(.25))
cbm = cb.where(~((zc.abs() > 5) | (rep < 0.85 * rep.rolling(12, min_periods=6).median().shift(1)) | cb.isna()))
cbm = cbm.reindex(pd.period_range(cbm.index.min(), NOW, freq="M"))
rec, pace = cbm.shift(2).rolling(3, min_periods=2).mean(), cbm.shift(5).rolling(12, min_periods=8).mean()
F["F10 central bank buying mode"] = (rec > pace).astype(float).where(rec.notna() & pace.notna())
cp = pd.read_excel(f"{RAW}/manual_wgc_local_premiums.xlsx", sheet_name="Chinese premiums-discounts", header=None).iloc[5:, :2]
cp.columns = ["date", "prem"]; cp["date"] = pd.to_datetime(cp.date, errors="coerce"); cp = cp.dropna().set_index("date")
cpp = (100 * pd.to_numeric(cp.prem, errors="coerce") / g.reindex(cp.index).ffill()).dropna()
cpm = cpp.groupby(cpp.index.to_period("M")).mean()
F["F11 China premium vs 12m mean (pp)"] = cpm.rolling(3, min_periods=2).mean() - cpm.shift(3).rolling(12, min_periods=8).mean()
gp = pd.read_csv(f"{RAW}/gpr_monthly.csv"); gp = pd.Series(gp.GPR.values, index=pd.PeriodIndex(pd.to_datetime(gp.month), freq="M")).sort_index()
F["F12 geopolitical risk shock"] = 100 * np.log(gp / gp.shift(1).rolling(12, min_periods=12).mean())
F["F13 financial stress"] = mlast(rd("fred_STLFSI4_long.csv", "STLFSI4"))
F = F.reindex(me.index)
FAC = list(F.columns)
# expanding percentile of each factor in its own history up to t (min 24 observations)
P = pd.DataFrame(index=F.index)
for f_ in FAC:
    s = F[f_]
    P[f_] = [100 * (s.loc[:t].dropna() <= s[t]).mean() if pd.notna(s[t]) and s.loc[:t].notna().sum() >= 24 else np.nan for t in s.index]
F.round(3).to_csv(f"{OUT}/factors_monthly.csv"); P.round(1).to_csv(f"{OUT}/factor_percentiles.csv")

# ---------------- extremes (full sample, for the fingerprint tables)
R1 = r1.loc["2000-09":TEST_END]
worst10, best10 = R1.nsmallest(10), R1.nlargest(10)
def nonoverlap(series, k, largest):
    s = series.loc["2001-08":TEST_END].dropna().sort_values(ascending=not largest); pick = []
    for t, v in s.items():
        if all(abs((t - p).n) >= 12 for p in pick): pick.append(t)
        if len(pick) == k: break
    return series.loc[pick]
worst12, best12 = nonoverlap(r12, 5, False), nonoverlap(r12, 5, True)

def fingerprint(months, start_offset):
    """Factor values and percentiles at the end of the month before each extreme began."""
    rows = []
    for t, v in months.items():
        b = t - start_offset
        rows.append({"extreme_month": str(t), "move_pct": round(v, 1), "fingerprint_at": str(b),
                     **{f_: round(F.at[b, f_], 2) if b in F.index and pd.notna(F.at[b, f_]) else np.nan for f_ in FAC},
                     **{f_ + " [pct]": round(P.at[b, f_], 0) if b in P.index and pd.notna(P.at[b, f_]) else np.nan for f_ in FAC}})
    return pd.DataFrame(rows)
FP = {"worst_months": fingerprint(worst10, 1), "best_months": fingerprint(best10, 1),
      "worst_12m": fingerprint(worst12, 12), "best_12m": fingerprint(best12, 12)}
for k, v in FP.items(): v.to_csv(f"{OUT}/fingerprint_{k}.csv", index=False)


def zones(pct_rows):
    """Factor zone from the median percentile of extreme fingerprints: 'high' (>=80), 'low' (<=20) or None."""
    med = pct_rows.median()
    return {f_: ("high" if med[f_] >= 80 else "low" if med[f_] <= 20 else None) for f_ in FAC if pd.notna(med.get(f_, np.nan))}


def score_at(t, zone):
    n_in, n_av = 0, 0
    for f_, z in zone.items():
        if z is None or pd.isna(P.at[t, f_]): continue
        n_av += 1; n_in += int(P.at[t, f_] >= 80 if z == "high" else P.at[t, f_] <= 20)
    return n_in, n_av

# ---------------- expanding confirmatory-signal test (monthly), from Jan 2010
pct_prev = P.shift(1)                                             # fingerprint = month before the extreme
rows = []
for t in pd.period_range("2010-01", TEST_END - 1, freq="M"):
    hist = r1.loc["2000-09":t].dropna()
    w10, b10 = hist.nsmallest(10).index, hist.nlargest(10).index
    zc_, zr_ = zones(pct_prev.loc[w10, FAC]), zones(pct_prev.loc[b10, FAC])
    sc, na = score_at(t, zc_); sr, nr = score_at(t, zr_)
    nxt = r1.get(t + 1, np.nan)
    rows.append({"month": t, "crash_score": sc, "crash_factors_with_zone": na, "rally_score": sr, "rally_factors_with_zone": nr,
                 "next_month_ret": nxt, "big_fall": float(nxt < hist.quantile(.10)), "big_rally": float(nxt > hist.quantile(.90)),
                 "crash_zone_factors": "; ".join(f"{k}:{v}" for k, v in zc_.items() if v), "rally_zone_factors": "; ".join(f"{k}:{v}" for k, v in zr_.items() if v)})
S = pd.DataFrame(rows).set_index("month"); S.to_csv(f"{OUT}/signal_test_monthly.csv")

def auc_ci(y, s, B=4000, L=6):
    y, s = np.asarray(y), np.asarray(s, float); n = len(y); st = np.arange(n - L + 1); out = []
    if len(set(y)) < 2 or len(set(s)) < 2: return np.nan, np.nan, np.nan
    for _ in range(B):
        i = np.concatenate([np.arange(a, a + L) for a in rng.choice(st, int(np.ceil(n / L)))])[:n]
        if len(set(y[i])) == 2 and len(set(s[i])) > 1: out.append(roc_auc_score(y[i], s[i]))
    return roc_auc_score(y, s), np.percentile(out, 5), np.percentile(out, 95)
sig = []
for lab, sc, y in [("crash score -> big fall next month", "crash_score", "big_fall"), ("rally score -> big rally next month", "rally_score", "big_rally")]:
    a, lo, hi = auc_ci(S[y], S[sc])
    by = S.groupby(S[sc].clip(upper=3))[y].agg(["size", "mean"]).round(3)
    sig.append({"test": lab, "months": len(S), "AUC": round(a, 3), "ci90_low": round(lo, 3), "ci90_high": round(hi, 3),
                "useful_signal": bool(lo > 0.5), "base_rate": round(S[y].mean(), 3),
                "by_score (months, chance)": "; ".join(f"score {int(k)}{'+' if k == 3 else ''}: {int(r['size'])}, {r['mean']:.0%}" for k, r in by.iterrows())})
SIG = pd.DataFrame(sig); SIG.to_csv(f"{OUT}/signal_test_summary.csv", index=False)
# EXPLORATORY (not pre-registered): does the crash score add anything beyond gold's own volatility and recent fall?
ex = []
Pt = P.reindex(S.index)
for lab, sc in [("volatility alone (F7 percentile)", Pt["F7 gold volatility 3m (%/month)"]),
                ("recent fall alone (100 - F6 percentile)", 100 - Pt["F6 gold 3m return (%)"]),
                ("crash score (pre-registered)", S.crash_score)]:
    ok = sc.notna(); a, lo, hi = auc_ci(S.big_fall[ok], sc[ok]); ex.append({"signal": lab, "months": int(ok.sum()), "AUC": round(a, 3), "ci90_low": round(lo, 3), "ci90_high": round(hi, 3)})
# crash score without F6 and F7
rows_ = []
for t in S.index:
    zc2 = {k: v for k, v in zones(pct_prev.loc[r1.loc["2000-09":t].dropna().nsmallest(10).index, FAC]).items() if not k.startswith(("F6", "F7"))}
    rows_.append(score_at(t, zc2)[0])
a, lo, hi = auc_ci(S.big_fall, pd.Series(rows_, index=S.index)); ex.append({"signal": "crash score without F6, F7 (buyers & rates only)", "months": len(S), "AUC": round(a, 3), "ci90_low": round(lo, 3), "ci90_high": round(hi, 3)})
EX = pd.DataFrame(ex); EX.to_csv(f"{OUT}/exploratory_signal_decomposition.csv", index=False)

# ---------------- matched vs unmatched extremes (leave-one-out fingerprint, percentiles as of that time)
mrows = []
for kind, ext in [("worst month", worst10), ("best month", best10)]:
    for t, v in ext.items():
        others = ext.index.drop(t)
        zn = zones(pct_prev.loc[others, FAC]); s_, n_ = score_at(t - 1, zn)
        mrows.append({"kind": kind, "month": str(t), "move_pct": round(v, 1), "score_before": s_, "of_factors": n_})
M = pd.DataFrame(mrows)
thr = {"worst month": S.crash_score.median(), "best month": S.rally_score.median()}
M["typical_score_all_months"] = M.kind.map(thr)
M["label"] = np.where(M.score_before > M.typical_score_all_months, "fingerprint matched", "shock-driven / unconventional")
M.to_csv(f"{OUT}/extremes_matched_vs_shock.csv", index=False)

# ---------------- latest reading (end-Nov 2026): bounds as prices, today's factors vs fingerprints
last = B.loc[NOW]
px = last.price
bounds_now = pd.DataFrame({
    "move_pct": [last.floor1, last.p5_1, last.p95_1, last.ceil1, last.floor12, last.p5_12, last.p95_12, last.ceil12],
    "vol_scaled_move_pct": [last.vfloor1, last.vp5_1, last.vp95_1, last.vceil1, last.vfloor12, np.nan, np.nan, last.vceil12]},
    index=["1m record floor", "1m 1-in-20 low", "1m 1-in-20 high", "1m record ceiling",
           "12m record floor", "12m 1-in-20 low", "12m 1-in-20 high", "12m record ceiling"])
bounds_now["price_level"] = (px * (1 + bounds_now.move_pct / 100)).round(0)
bounds_now["vol_scaled_price"] = (px * (1 + bounds_now.vol_scaled_move_pct / 100)).round(0)
bounds_now.round(1).to_csv(f"{OUT}/latest_bounds_nov2026.csv")
fp_w, fp_b = FP["worst_months"], FP["best_months"]
asof = {f_: (F[f_].loc[NOW - 3:NOW].last_valid_index()) for f_ in FAC}
nowF = pd.Series({f_: F.at[asof[f_], f_] if asof[f_] is not None else np.nan for f_ in FAC})
nowP = pd.Series({f_: P.at[asof[f_], f_] if asof[f_] is not None else np.nan for f_ in FAC})
cmp_ = pd.DataFrame({"now (latest)": nowF.round(2), "as of": pd.Series({f_: str(asof[f_]) for f_ in FAC}), "now percentile": nowP.round(0),
                     "crash fingerprint median": fp_w[FAC].median().round(2), "crash median percentile": fp_w[[f + " [pct]" for f in FAC]].median().values.round(0),
                     "rally fingerprint median": fp_b[FAC].median().round(2), "rally median percentile": fp_b[[f + " [pct]" for f in FAC]].median().values.round(0)})
zc_all, zr_all = zones(pct_prev.loc[worst10.index, FAC]), zones(pct_prev.loc[best10.index, FAC])
cmp_["crash zone"] = [zc_all.get(f_) for f_ in FAC]; cmp_["rally zone"] = [zr_all.get(f_) for f_ in FAC]
inz = lambda f_, z: (np.nan if pd.isna(nowP[f_]) else (None if z is None else bool(nowP[f_] >= 80 if z == "high" else nowP[f_] <= 20)))
cmp_["now in crash zone"] = [inz(f_, zc_all.get(f_)) for f_ in FAC]
cmp_["now in rally zone"] = [inz(f_, zr_all.get(f_)) for f_ in FAC]
now_scores = {"crash_score_now": int(sum(v is True for v in cmp_["now in crash zone"])), "crash_factors_with_zone_and_data": int(sum(v in (True, False) for v in cmp_["now in crash zone"])),
              "rally_score_now": int(sum(v is True for v in cmp_["now in rally zone"])), "rally_factors_with_zone_and_data": int(sum(v in (True, False) for v in cmp_["now in rally zone"]))}
pd.Series(now_scores).to_csv(f"{OUT}/latest_scores_nov2026.csv")
cmp_.to_csv(f"{OUT}/latest_vs_fingerprints_nov2026.csv")

# ---------------- chart: running floor/ceiling (1 month) vs actual next-month move
fig, ax = plt.subplots(figsize=(11, 4.8), dpi=200)
TT = B.loc["2005-08":TEST_END]; xx = (TT.index + 1).to_timestamp()
ax.fill_between(xx, TT.floor1, TT.ceil1, color="#2a78d6", alpha=0.10, lw=0, label="record floor-ceiling so far")
ax.fill_between(xx, TT.p5_1, TT.p95_1, color="#2a78d6", alpha=0.22, lw=0, label="1-in-20 band so far")
ax.plot(xx, TT.next1, color="#1f1f1e", lw=0.9, label="actual monthly move")
br = TT[(TT.next1 < TT.floor1) | (TT.next1 > TT.ceil1)]
ax.scatter((br.index + 1).to_timestamp(), br.next1, color="#eb6834", zorder=5, s=30, label="record broken")
ax.axhline(0, color="#999", lw=0.6); ax.set_ylabel("gold, % move in the month")
ax.set_title("Gold's monthly move vs the running record floor and ceiling (COMEX futures, 2005–2026)", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.06))
for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
fig.savefig(f"{OUT}/running_bounds_1m.png", bbox_inches="tight", facecolor="white")

pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 60)
print("BREACH TEST"); print(BT.drop(columns=["floor_broken_in", "ceiling_broken_in"]).to_string()); print(BT[["floor_broken_in", "ceiling_broken_in"]].to_string())
print("keep vol-scaled:", VOL_KEEP)
print("\nSIGNAL TEST"); print(SIG.to_string(index=False)); print(EX.to_string(index=False))
print("\nZONES (full sample) crash:", {k: v for k, v in zc_all.items() if v}, "\nrally:", {k: v for k, v in zr_all.items() if v})
print("\nMATCHED VS SHOCK"); print(M.to_string(index=False))
print("\nWORST MONTH FINGERPRINTS"); print(fp_w[["extreme_month", "move_pct"] + [f + " [pct]" for f in FAC]].to_string(index=False))
print("\nBEST MONTH FINGERPRINTS"); print(fp_b[["extreme_month", "move_pct"] + [f + " [pct]" for f in FAC]].to_string(index=False))
print("\n12m extremes:", worst12.round(1).to_dict(), best12.round(1).to_dict())
print("\nLATEST BOUNDS", NOW, "price", round(px, 1)); print(bounds_now.round(1).to_string())
print("\nLATEST VS FINGERPRINTS"); print(cmp_.to_string()); print(now_scores)
