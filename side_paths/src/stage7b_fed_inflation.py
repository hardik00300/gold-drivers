"""
Stage 7 extension (Amendment 9, docs/preregistration.md section 20): Fed policy and inflation in the crash/rally fingerprint.
Run from project root (after stage7_extremes.py):  python side_paths/src/stage7b_fed_inflation.py
Re-runs the Stage 7 code to get the same factors and test, adds F14-F16, re-runs the expanding signal test with F1-F16,
and compares AUC with F1-F13 (paired block bootstrap). Adds a Fed-surprise scenario layer to the latest bounds.
CPI is published about two weeks after the month ends, so at the end of month t the latest CPI used is month t-1.
Outputs: side_paths/outputs/stage7_fed/
"""
import os, runpy
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ns = runpy.run_path("src/stage7_extremes.py", run_name="stage7")           # same data, functions and test as Stage 7
OUT = "side_paths/outputs/stage7_fed"; os.makedirs(OUT, exist_ok=True)
F, P, r1, me, FAC13, S13 = ns["F"], ns["P"], ns["r1"], ns["me"], list(ns["FAC"]), ns["S"]
rd, mlast, TEST_END, NOW, B = ns["rd"], ns["mlast"], ns["TEST_END"], ns["NOW"], ns["B"]
rng = np.random.default_rng(20)

ff_d = mlast(rd("fred_DFF_long.csv", "DFF"))
F["F14 expected Fed direction: 2y minus fed funds (pp)"] = mlast(rd("fred_DGS2_long.csv", "DGS2")) - ff_d
cpi = pd.read_csv("data/raw/fred_CPIAUCSL_long.csv", parse_dates=["date"]).set_index("date").CPIAUCSL.astype(float)
cpi.index = cpi.index.to_period("M"); yoy = 100 * (cpi / cpi.shift(12) - 1)
F["F15 inflation trend: 3m change in CPI y/y (pp)"] = yoy.diff(3).shift(1)          # month t uses CPI up to t-1
F["F16 inflation expectations: 3m change in breakeven (bp)"] = 100 * mlast(rd("fred_T10YIE_long.csv", "T10YIE")).diff(3)
NEW = [c for c in F.columns if c.startswith(("F14", "F15", "F16"))]
for f_ in NEW:
    s = F[f_].reindex(me.index); F[f_] = s
    P[f_] = [100 * (s.loc[:t].dropna() <= s[t]).mean() if pd.notna(s[t]) and s.loc[:t].notna().sum() >= 24 else np.nan for t in s.index]

ns["FAC"][:] = FAC13 + NEW                                                         # zones() and score_at() read FAC
zones, score_at, pct_prev = ns["zones"], ns["score_at"], P.shift(1)
rows = []
for t in S13.index:
    hist = r1.loc["2000-09":t].dropna()
    zc_, zr_ = zones(pct_prev.loc[hist.nsmallest(10).index, ns["FAC"]]), zones(pct_prev.loc[hist.nlargest(10).index, ns["FAC"]])
    rows.append({"month": t, "crash_score_16": score_at(t, zc_)[0], "rally_score_16": score_at(t, zr_)[0],
                 "crash_zone_new": "; ".join(f"{k[:3]}:{v}" for k, v in zc_.items() if v and k in NEW),
                 "rally_zone_new": "; ".join(f"{k[:3]}:{v}" for k, v in zr_.items() if v and k in NEW)})
S16 = pd.DataFrame(rows).set_index("month").join(S13[["crash_score", "rally_score", "big_fall", "big_rally", "next_month_ret"]])
S16.to_csv(f"{OUT}/signal_test_monthly_16.csv")


def paired(y, a, b, B_=4000, L=6):
    y, a, b = map(lambda v: np.asarray(v, float), (y, a, b)); n = len(y); st = np.arange(n - L + 1); d = []
    for _ in range(B_):
        i = np.concatenate([np.arange(s, s + L) for s in rng.choice(st, int(np.ceil(n / L)))])[:n]
        if len(set(y[i])) == 2 and len(set(a[i])) > 1 and len(set(b[i])) > 1:
            d.append(roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]))
    return roc_auc_score(y, a), roc_auc_score(y, b), np.percentile(d, 5), np.percentile(d, 95)
res = []
for lab, a, b, y in [("crash", "crash_score", "crash_score_16", "big_fall"), ("rally", "rally_score", "rally_score_16", "big_rally")]:
    a13, a16, lo, hi = paired(S16[y], S16[a], S16[b])
    by = S16.groupby(S16[b].clip(upper=3))[y].agg(["size", "mean"])
    res.append({"signal": lab, "AUC_F1_F13": round(a13, 3), "AUC_F1_F16": round(a16, 3), "difference": round(a16 - a13, 3),
                "diff_ci90_low": round(lo, 3), "diff_ci90_high": round(hi, 3), "Fed_inflation_improve": bool(lo > 0),
                "by_score_16 (months, chance)": "; ".join(f"score {int(k)}{'+' if k == 3 else ''}: {int(r['size'])}, {r['mean']:.0%}" for k, r in by.iterrows()),
                "new_factors_with_zone_at_end": S16[lab + "_zone_new"].iloc[-1]})
RES = pd.DataFrame(res); RES.to_csv(f"{OUT}/fed_inflation_test.csv", index=False)

# zones of the new factors over the full sample, and today's values
w10, b10 = r1.loc["2000-09":TEST_END].nsmallest(10).index, r1.loc["2000-09":TEST_END].nlargest(10).index
zc_all, zr_all = zones(pct_prev.loc[w10, ns["FAC"]]), zones(pct_prev.loc[b10, ns["FAC"]])
now = pd.DataFrame({"value_now": F.loc[NOW, NEW].round(2), "percentile_now": P.loc[NOW, NEW].round(0),
                    "crash_median_percentile": pct_prev.loc[w10, NEW].median().round(0), "crash_zone": [zc_all.get(f) for f in NEW],
                    "rally_median_percentile": pct_prev.loc[b10, NEW].median().round(0), "rally_zone": [zr_all.get(f) for f in NEW]})
now.to_csv(f"{OUT}/new_factors_now_vs_extremes.csv")
crash_now_16 = score_at(NOW, zc_all); rally_now_16 = score_at(NOW, zr_all)

# ---------------- scenario layer: Fed-day real-yield surprise shifts the 1-month bounds (Stage 8, 2022-26 Fed-day effect)
EFF = -1.52 / 10                                                               # % gold per +1 bp real-yield surprise on a Fed day
last = B.loc[NOW]; px = last.price; sc = []
for s_bp, lab in [(-25, "dovish surprise -25 bp"), (-10, "dovish surprise -10 bp"), (0, "no surprise"), (10, "hawkish surprise +10 bp"), (25, "hawkish surprise +25 bp")]:
    shift = EFF * s_bp
    sc.append({"Fed scenario (real-yield surprise)": lab, "gold shift on the day (%)": round(shift, 1),
               "1-in-20 low ($)": round(px * (1 + (last.p5_1 + shift) / 100)), "1-in-20 high ($)": round(px * (1 + (last.p95_1 + shift) / 100)),
               "record floor ($)": round(px * (1 + (last.floor1 + shift) / 100)), "record ceiling ($)": round(px * (1 + (last.ceil1 + shift) / 100))})
SC = pd.DataFrame(sc); SC.to_csv(f"{OUT}/fed_surprise_scenarios_nov2026.csv", index=False)

# ---------------- exploratory: high crash score months, Fed cut that month vs not
ffm = pd.read_csv("data/raw/fred_FEDFUNDS_long.csv", parse_dates=["date"]).set_index("date").FEDFUNDS.astype(float)
ffm.index = ffm.index.to_period("M")
S16["fed_cut_next_month"] = (ffm.diff().reindex(S16.index + 1).values < -0.10)
hi_ = S16[S16.crash_score >= 3]
EXP = hi_.groupby("fed_cut_next_month").big_fall.agg(["size", "mean"]).rename(columns={"size": "months", "mean": "chance_big_fall"}).round(3)
EXP.to_csv(f"{OUT}/exploratory_high_score_fed_cut.csv")
low_ = S16[S16.crash_score < 3].groupby("fed_cut_next_month").big_fall.agg(["size", "mean"]).round(3)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 80)
print(RES.to_string(index=False)); print(now.to_string()); print("crash score now (16):", crash_now_16, "rally:", rally_now_16)
print(SC.to_string(index=False)); print("\nHigh score (>=3), cut next month:"); print(EXP.to_string()); print("Low score:"); print(low_.to_string())
pd.Series({"crash_score_now_16": crash_now_16[0], "crash_factors_16": crash_now_16[1], "rally_score_now_16": rally_now_16[0]}).to_csv(f"{OUT}/latest_scores_16.csv")
