"""
Stage 2 Part D (Amendment 3, docs/preregistration.md section 14): buyer-state odds. Tests H6.
Run from project root:  python side_paths/src/stage2d_odds.py
Outcome: GLD month-end close higher after 3 months (main) / 6 months (check).
States S1-S7 known at the end of month t. Logistic regression fitted on 2010-19, tested once on 2020-26.
Pre-registered: Brier skill vs the 2010-19 base rate, AUC, calibration (5 bins), block bootstrap (6-month blocks),
non-overlapping check (every third month), state tables (cells >= 10 months). H6: test BSS > 0 and its 90% CI excludes 0.
Exploratory (labelled in outputs): nested models, tougher benchmark (test-period base rate), current reading.
Outputs: side_paths/outputs/stage2d/
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW, OUT = "data/raw", "side_paths/outputs/stage2d"; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261203)
M = pd.period_range("2010-01", "2026-10", freq="M")

# ---------------- gold: GLD daily -> month-end close, trailing 12-month high, forward returns
g = pd.read_csv(f"{RAW}/yahoo_gld.csv", parse_dates=["date"]).set_index("date").close.astype(float).dropna()
g = g.loc[:"2026-11-30"]                                             # complete months only (study cut-off)
me = g.groupby(g.index.to_period("M")).last()
high12 = pd.Series({p: g[(g.index > (p - 12).to_timestamp(how="end")) & (g.index <= p.to_timestamp(how="end"))].max() for p in me.index})
S = pd.DataFrame(index=M)
S["price"] = me.reindex(M)
S["dd"] = 100 * (me / high12 - 1).reindex(M)
S["dd_full_window"] = [(g.index.min() <= (p - 12).to_timestamp(how="end")) for p in M]   # 12 months of history available
for h in (3, 6):
    fwd = 100 * np.log(me.shift(-h) / me)
    S[f"fwd{h}"] = fwd.reindex(M); S[f"up{h}"] = (S[f"fwd{h}"] > 0).astype(float).where(S[f"fwd{h}"].notna())

# ---------------- states
e = pd.read_csv("data/processed/gold_monthend.csv", index_col=0); e.index = pd.PeriodIndex(e.index, freq="M")
S["S1_band"] = pd.cut(-S.dd, [-0.001, 2, 5, 15, 100], labels=["<2%", "2-5%", "5-15%", ">15%"], right=False)
S["S2_ry_falling"] = (e.lvl_C1_real10.diff(3) < 0).astype(float).where(e.lvl_C1_real10.diff(3).notna())
S["S3_usd_falling"] = (e.lvl_C3_usd.diff(3) < 0).astype(float).where(e.lvl_C3_usd.diff(3).notna())

# S4: central banks, IMF reported (full history from 2002), same flags as build_dataset.py
x = pd.read_excel(f"{RAW}/manual_wgc_central_banks.xlsx", sheet_name="Monthly", header=None)
x = x.loc[:, x.iloc[0].notna()]
cbt = x.iloc[1:].set_index(0).iloc[:, 1:]; cbt.columns = pd.to_datetime(x.iloc[0, 2:].values).to_period("M")
cbt = cbt.apply(pd.to_numeric, errors="coerce").drop(index=["Turkey*"], errors="ignore")
cb, rep = cbt.sum(min_count=1), cbt.notna().sum()
z = (cb - cb.median()) / (cb.quantile(.75) - cb.quantile(.25))
incomplete = (rep < 0.85 * rep.rolling(12, min_periods=6).median().shift(1)) | cb.isna()
cbm = cb.where(~((z.abs() > 5) | incomplete))
cbm = cbm.reindex(pd.period_range(cbm.index.min(), "2026-10", freq="M"))
recent = cbm.shift(2).rolling(3, min_periods=2).mean()          # months t-4..t-2
pace = cbm.shift(5).rolling(12, min_periods=8).mean()           # months t-16..t-5
S["S4_cb_buying_mode"] = (recent > pace).astype(float).where(recent.notna() & pace.notna()).reindex(M)

# S5: CFTC managed-money net % OI, last report of the month, vs 80th pct of previous 36 months
c = pd.read_csv(f"{RAW}/cftc_cot_gold_weekly.csv", parse_dates=["date"]).set_index("date").sort_index()
mm = (100 * (c.M_Money_Positions_Long_All - c.M_Money_Positions_Short_All) / c.Open_Interest_All)
mm = mm.groupby(mm.index.to_period("M")).last()
p80 = mm.shift(1).rolling(36, min_periods=30).quantile(0.8)
S["S5_crowded"] = (mm > p80).astype(float).where(p80.notna()).reindex(M)
S["mm_net_pct_oi"] = mm.reindex(M)

# S6: China premium, last-3-month mean vs previous-12-month mean (series from build_dataset, 2010+; earlier history rebuilt)
cp = e.lvl_N8_china_prem
S["S6_china_firm"] = (cp.rolling(3, min_periods=2).mean() > cp.shift(3).rolling(12, min_periods=8).mean()).astype(float).where(
    cp.shift(3).rolling(12, min_periods=8).mean().notna()).reindex(M)

# S7: Western ETF flow over the last 3 months
wf = (e.S_etf_north_flow_t + e.S_etf_europe_flow_t).rolling(3, min_periods=3).sum()
S["S7_west_inflow"] = (wf > 0).astype(float).where(wf.notna()).reindex(M)

for b in ["2-5%", "5-15%", ">15%"]:
    S[f"S1_{b}"] = (S.S1_band == b).astype(float).where(S.S1_band.notna())
FULL = ["S1_2-5%", "S1_5-15%", "S1_>15%", "S2_ry_falling", "S3_usd_falling", "S4_cb_buying_mode", "S5_crowded", "S6_china_firm", "S7_west_inflow"]
S.to_csv(f"{OUT}/states_monthly.csv")

# ---------------- samples: training outcomes must end by Dec 2019
def sample(h):
    d = S.dropna(subset=FULL + [f"up{h}"])
    d = d[d.dd_full_window]
    tr = d[(d.index <= pd.Period("2019-12", freq="M") - h)]
    te = d[(d.index >= pd.Period("2020-01", freq="M"))]
    return tr, te

brier = lambda y, p: float(np.mean((y - p) ** 2))
def bss(y, p, base): return 1 - brier(y, p) / brier(y, np.full(len(y), base))

def block_boot(y, p, base, B=2000, L=6):
    n = len(y); out = []
    starts = np.arange(n - L + 1)
    for _ in range(B):
        idx = np.concatenate([np.arange(s, s + L) for s in rng.choice(starts, int(np.ceil(n / L)))])[:n]
        out.append(bss(y[idx], p[idx], base))
    return np.percentile(out, [5, 95])

def fit_eval(xs, h, label):
    tr, te = sample(h)
    m = sm.Logit(tr[f"up{h}"], sm.add_constant(tr[xs])).fit(disp=0)
    base = tr[f"up{h}"].mean()
    p_te = m.predict(sm.add_constant(te[xs], has_constant="add")).values; y_te = te[f"up{h}"].values
    p_tr = m.predict(sm.add_constant(tr[xs], has_constant="add")).values
    lo, hi = block_boot(y_te, p_te, base)
    nov = slice(0, None, 3)
    res = {"model": label, "horizon_m": h, "train_months": len(tr), "test_months": len(te),
           "train_start": str(tr.index.min()), "test_end": str(te.index.max()),
           "base_rate_train": round(base, 3), "up_rate_test": round(y_te.mean(), 3),
           "train_auc": round(roc_auc_score(tr[f"up{h}"], p_tr), 3),
           "test_brier_model": round(brier(y_te, p_te), 4), "test_brier_base": round(brier(y_te, np.full(len(y_te), base)), 4),
           "test_BSS": round(bss(y_te, p_te, base), 3), "BSS_90ci_low": round(lo, 3), "BSS_90ci_high": round(hi, 3),
           "test_auc": round(roc_auc_score(y_te, p_te), 3) if len(set(y_te)) > 1 else np.nan,
           "nonoverlap_BSS": round(bss(y_te[nov], p_te[nov], base), 3),
           "nonoverlap_auc": round(roc_auc_score(y_te[nov], p_te[nov]), 3) if len(set(y_te[nov])) > 1 else np.nan,
           "nonoverlap_n": len(y_te[nov]),
           "BSS_vs_test_base_rate (exploratory)": round(bss(y_te, p_te, y_te.mean()), 3)}
    return res, m, te.assign(p=p_te), tr.assign(p=p_tr)

# ---------------- pre-registered: full model, 3m (main) and 6m (check)
results, keep = [], {}
for h in (3, 6):
    r, m, te, tr = fit_eval(FULL, h, "Full S1-S7 (pre-registered)")
    results.append(r); keep[h] = (m, te, tr)
    pd.DataFrame({"coef": m.params, "odds_ratio": np.exp(m.params), "p (naive, overlapping)": m.pvalues}).round(3).to_csv(f"{OUT}/coefficients_{h}m.csv")

# ---------------- exploratory: nested models (3m)
NESTED = {"S1 drawdown only": ["S1_2-5%", "S1_5-15%", "S1_>15%"],
          "S2-S3 rates & dollar only": ["S2_ry_falling", "S3_usd_falling"],
          "S1 + rates & dollar": ["S1_2-5%", "S1_5-15%", "S1_>15%", "S2_ry_falling", "S3_usd_falling"],
          "S1 + central bank mode": ["S1_2-5%", "S1_5-15%", "S1_>15%", "S4_cb_buying_mode"],
          "Buyers only S4-S7": ["S4_cb_buying_mode", "S5_crowded", "S6_china_firm", "S7_west_inflow"]}
for lab, xs in NESTED.items():
    results.append(fit_eval(xs, 3, lab + " (exploratory)")[0])
R = pd.DataFrame(results); R.to_csv(f"{OUT}/model_results.csv", index=False)
H6 = bool((R.iloc[0].test_BSS > 0) and (R.iloc[0].BSS_90ci_low > 0))

# ---------------- calibration (pre-registered, 3m)
m3, te3, tr3 = keep[3]
bins = pd.cut(te3.p, [0, .2, .4, .6, .8, 1.0], include_lowest=True)
cal = te3.groupby(bins, observed=False).agg(months=("up3", "size"), mean_predicted=("p", "mean"), actual_up_rate=("up3", "mean")).round(3)
cal.to_csv(f"{OUT}/calibration_test_3m.csv")

# ---------------- state tables (pre-registered): P(up 3m) by S1 band x each indicator, cells >= 10
tabs = []
d_all = S.dropna(subset=["up3", "S1_band"]); d_all = d_all[d_all.dd_full_window]
for period, d in [("2010-19", d_all[d_all.index <= pd.Period("2019-09", freq="M")]), ("2020-26", d_all[d_all.index >= pd.Period("2020-01", freq="M")])]:
    for ind in ["S2_ry_falling", "S3_usd_falling", "S4_cb_buying_mode", "S5_crowded", "S6_china_firm", "S7_west_inflow"]:
        for (band, v), gq in d.dropna(subset=[ind]).groupby(["S1_band", ind], observed=True):
            tabs.append({"period": period, "indicator": ind, "value": int(v), "S1_band": band, "months": len(gq),
                         "P_up_3m": round(gq.up3.mean(), 2) if len(gq) >= 10 else np.nan,
                         "avg_3m_return_pct": round(gq.fwd3.mean(), 2) if len(gq) >= 10 else np.nan})
    for band, gq in d.groupby("S1_band", observed=True):
        tabs.append({"period": period, "indicator": "S1 alone", "value": np.nan, "S1_band": band, "months": len(gq),
                     "P_up_3m": round(gq.up3.mean(), 2) if len(gq) >= 10 else np.nan, "avg_3m_return_pct": round(gq.fwd3.mean(), 2) if len(gq) >= 10 else np.nan})
T = pd.DataFrame(tabs); T.to_csv(f"{OUT}/state_tables.csv", index=False)

# ---------------- current reading (exploratory): latest month with all states known
cur = S.dropna(subset=FULL).iloc[-1:]
p_now = float(m3.predict(sm.add_constant(cur[FULL], has_constant="add")).iloc[0])
current = {"month": str(cur.index[0]), "gold_vs_12m_high_pct": round(float(cur.dd.iloc[0]), 1), "S1_band": str(cur.S1_band.iloc[0]),
           **{k: int(cur[k].iloc[0]) for k in FULL[3:]}, "P_up_3m_model": round(p_now, 2), "base_rate_2010_19": round(tr3.up3.mean(), 2)}
pd.Series(current).to_csv(f"{OUT}/current_reading.csv")

# ---------------- charts
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200, gridspec_kw={"width_ratios": [1, 2]})
ax = axs[0]
ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--")
cc = cal[cal.months > 0]
ax.scatter(cc.mean_predicted, cc.actual_up_rate, s=cc.months * 4, color="#2a78d6", zorder=3)
for _, rr in cc.iterrows(): ax.annotate(f"{int(rr.months)}", (rr.mean_predicted, rr.actual_up_rate), xytext=(6, -4), textcoords="offset points", fontsize=8)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("predicted chance gold is higher in 3 months"); ax.set_ylabel("actual share of months it was")
ax.set_title("Calibration, test 2020–26", loc="left", fontsize=10, fontweight="bold")
ax = axs[1]
x_ = te3.index.to_timestamp()
ax.plot(x_, te3.p, color="#2a78d6", lw=1.8, label="model: chance higher in 3 months")
ax.scatter(x_, te3.up3 * 1.04 - 0.02, c=np.where(te3.up3 == 1, "#1baf7a", "#eb6834"), s=10, label="outcome (top = up, bottom = down)")
ax.axhline(tr3.up3.mean(), color="#8a8984", ls="--", lw=1, label=f"base rate 2010–19 ({tr3.up3.mean():.0%})")
ax.set_ylim(-0.05, 1.05); ax.set_title("Model probability vs what happened, test 2020–26", loc="left", fontsize=10, fontweight="bold")
ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
for a in axs:
    for s_ in ["top", "right"]: a.spines[s_].set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUT}/test_calibration_and_path.png", bbox_inches="tight", facecolor="white")

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(R.T.to_string()); print("\nH6 supported:", H6)
print("\nCoefficients 3m:"); print(pd.read_csv(f"{OUT}/coefficients_3m.csv").to_string(index=False))
print("\nCalibration:"); print(cal.to_string())
print("\nS1 alone:"); print(T[T.indicator == "S1 alone"].to_string(index=False))
print("\nCurrent:", current)
pd.Series({"H6_supported": H6}).to_csv(f"{OUT}/h6_result.csv")

# ================= EXPLORATORY (not pre-registered): why did the fixed model fail, and does real-time learning help?
# Walk-forward: at each test month t, refit on all months whose 3-month outcome is known by t (s <= t-3).
# Benchmark = the base rate known at t (same months). Also a 60-month rolling window.
d = S.dropna(subset=FULL + ["up3"]); d = d[d.dd_full_window]
wf_rows = []
for t in d.index[d.index >= pd.Period("2020-01", freq="M")]:
    for win, lab in [(None, "expanding"), (60, "rolling 60m")]:
        hist = d[d.index <= t - 3]
        if win: hist = hist.iloc[-win:]
        for mname, xs in [("Full S1-S7", FULL), ("S1 drawdown only", NESTED["S1 drawdown only"]), ("S1 + central bank mode", NESTED["S1 + central bank mode"])]:
            try:
                mm_ = sm.Logit(hist.up3, sm.add_constant(hist[xs])).fit(disp=0, maxiter=200)
                p = float(mm_.predict(sm.add_constant(d.loc[[t], xs], has_constant="add")).iloc[0])
            except Exception:
                p = np.nan
            wf_rows.append({"month": t, "window": lab, "model": mname, "p": p, "base": hist.up3.mean(), "y": d.loc[t, "up3"]})
W = pd.DataFrame(wf_rows).dropna()
wf = []
for (win, mname), gq in W.groupby(["window", "model"]):
    for per, gg in [("2020-26", gq), ("2022-26", gq[gq.month >= pd.Period("2022-01", freq="M")])]:
        y, p, b = gg.y.values, gg.p.values, gg.base.values
        bs = 1 - brier(y, p) / brier(y, b)
        boots = []
        n = len(y); starts = np.arange(n - 5)
        for _ in range(2000):
            idx = np.concatenate([np.arange(s, s + 6) for s in rng.choice(starts, int(np.ceil(n / 6)))])[:n]
            boots.append(1 - brier(y[idx], p[idx]) / brier(y[idx], b[idx]))
        wf.append({"window": win, "model": mname, "period": per, "months": n, "BSS_vs_realtime_base": round(bs, 3),
                   "ci90_low": round(np.percentile(boots, 5), 3), "ci90_high": round(np.percentile(boots, 95), 3),
                   "auc": round(roc_auc_score(y, p), 3), "nonoverlap_BSS": round(1 - brier(y[::3], p[::3]) / brier(y[::3], b[::3]), 3)})
WF = pd.DataFrame(wf); WF.to_csv(f"{OUT}/exploratory_walkforward.csv", index=False)
W.to_csv(f"{OUT}/exploratory_walkforward_predictions.csv", index=False)
print("\nEXPLORATORY walk-forward:"); print(WF.to_string(index=False))
