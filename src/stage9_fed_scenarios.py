"""
Stage 9 (Amendment 10, docs/preregistration.md section 21): Fed decision scenarios and gold, 2004-2026 (exploratory).
Run from project root:  python src/stage9_fed_scenarios.py
Outputs: outputs/stage9/
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW, OUT = "data/raw", "outputs/stage9"; os.makedirs(OUT, exist_ok=True)
rd = lambda f, c: pd.read_csv(f"{RAW}/{f}", na_values=".", parse_dates=["date"]).set_index("date")[c].astype(float).dropna().sort_index()
g = rd("yahoo_gold_futures_long.csv", "close").loc[:"2026-11-30"]
gld = rd("yahoo_gld_long.csv", "close")
dff, y2, ry = rd("fred_DFF_long.csv", "DFF"), rd("fred_DGS2_long.csv", "DGS2"), rd("fred_DFII10_long.csv", "DFII10")
days = g.index

ev = pd.read_csv(f"{RAW}/manual_event_dates.csv", parse_dates=["date"])
ev = ev[(ev.event == "FOMC") & (ev.date >= "2004-01-01")].copy()
ev["day0"] = ev.date.map(lambda d: days[days.searchsorted(d)] if days.searchsorted(d) < len(days) else pd.NaT)
ev = ev.dropna(subset=["day0"]).drop_duplicates("day0")


def ret(i0, a, b):                                    # % from close at index i0+a to close at i0+b
    if i0 + b >= len(g) or i0 + a < 0: return np.nan
    return 100 * (g.iloc[i0 + b] / g.iloc[i0 + a] - 1)


rows = []
for _, e in ev.iterrows():
    d0 = e.day0; i0 = days.get_loc(d0)
    before = dff[(dff.index < d0) & (dff.index >= d0 - pd.Timedelta(days=10))].tail(5).mean()
    after = dff[(dff.index > d0) & (dff.index <= d0 + pd.Timedelta(days=12))].head(5).mean()
    chg = np.round((after - before) / 0.25) * 0.25
    dy2 = round(100 * (y2.get(d0, np.nan) - y2[y2.index < d0].iloc[-1]), 1) if d0 in y2.index else np.nan   # rounded: exact 5 bp moves are "in line"
    dry = 100 * (ry.get(d0, np.nan) - ry[ry.index < d0].iloc[-1]) if d0 in ry.index else np.nan
    gd = 100 * (gld.get(d0, np.nan) / gld[gld.index < d0].iloc[-1] - 1) if d0 in gld.index and (gld.index < d0).any() else np.nan
    rows.append({"date": d0.date(), "note": e.note, "rate_change_pp": chg,
                 "decision": "hike" if chg > 0 else "cut" if chg < 0 else "hold",
                 "y2_change_bp": dy2, "real_yield_change_bp": dry,
                 "surprise": "hawkish" if dy2 > 5 else "dovish" if dy2 < -5 else "in line",
                 "gold_0_1": ret(i0, -1, 1), "gold_0_5": ret(i0, -1, 5), "gold_0_20": ret(i0, -1, 20), "gld_day0": gd})
M = pd.DataFrame(rows)
# Before 2009 the effective rate traded noisily around a single target, so use the Fed's announced target changes (pp)
TARGET = {"2004-06-30": .25, "2004-08-10": .25, "2004-09-21": .25, "2004-11-10": .25, "2004-12-14": .25,
          "2005-02-02": .25, "2005-03-22": .25, "2005-05-03": .25, "2005-06-30": .25, "2005-08-09": .25, "2005-09-20": .25,
          "2005-11-01": .25, "2005-12-13": .25, "2006-01-31": .25, "2006-03-28": .25, "2006-05-10": .25, "2006-06-29": .25,
          "2007-09-18": -.50, "2007-10-31": -.25, "2007-12-11": -.25, "2008-01-22": -.75, "2008-01-30": -.50, "2008-03-18": -.75,
          "2008-04-30": -.25, "2008-10-08": -.50, "2008-10-29": -.50, "2008-12-16": -.75}
pre = pd.to_datetime(M.date) < "2009-01-01"
M.loc[pre, "rate_change_pp"] = M.loc[pre, "date"].astype(str).map(TARGET).fillna(0.0)
M["decision"] = np.where(M.rate_change_pp > 0, "hike", np.where(M.rate_change_pp < 0, "cut", "hold"))
M.round(3).to_csv(f"{OUT}/fomc_meetings_2004_2026.csv", index=False)

# ---------------- 1. scenario matrix
def summ(x):
    return pd.Series({"meetings": len(x), "avg_gold_2day_pct": x.gold_0_1.mean(), "share_negative_2day": (x.gold_0_1 < 0).mean(),
                      "worst_2day_pct": x.gold_0_1.min(), "best_2day_pct": x.gold_0_1.max(), "avg_gold_20day_pct": x.gold_0_20.mean(),
                      "share_negative_20day": (x.gold_0_20 < 0).mean(), "avg_real_yield_bp": x.real_yield_change_bp.mean()})
MAT = M.groupby(["decision", "surprise"]).apply(summ).round(2)
MAT.loc[("all", "all"), :] = summ(M).round(2).values
MAT.to_csv(f"{OUT}/scenario_matrix.csv")
REG = M.assign(regime=np.where(pd.to_datetime(M.date) >= "2022-01-01", "2022-26", "2004-21")).groupby(["regime", "surprise"]).apply(summ).round(2)
REG.to_csv(f"{OUT}/scenario_by_surprise_and_regime.csv")
base20 = g.pct_change(20).shift(-20).mul(100)                                     # unconditional 20-day move, any day

# ---------------- 2. cycles
FIRST = {"first hike Jun 2004": "2004-06-30", "first hike Dec 2015": "2015-12-16", "first hike Mar 2022": "2022-03-16",
         "first hike Sep 2026": "2026-09-16", "first cut Sep 2007": "2007-09-18", "first cut Jul 2019": "2019-07-31", "first cut Sep 2024": "2024-09-18"}
paths, cyc = {}, []
for lab, d in FIRST.items():
    i0 = days.searchsorted(pd.Timestamp(d)); idx = np.arange(i0 - 126, min(i0 + 253, len(g)))
    p = pd.Series(100 * (g.iloc[idx].values / g.iloc[i0 - 1] - 1), index=idx - i0); paths[lab] = p
    cyc.append({"event": lab, "date": d, "6m_before_pct": round(100 * (g.iloc[i0 - 1] / g.iloc[i0 - 127] - 1), 1),
                "3m_after_pct": round(p.get(63, np.nan), 1), "6m_after_pct": round(p.get(126, np.nan), 1), "12m_after_pct": round(p.get(252, np.nan), 1)})
FULL = {"hiking 2004-06": ("2004-06-30", "2006-06-29"), "hiking 2015-18": ("2015-12-16", "2018-12-19"),
        "hiking 2022-23": ("2022-03-16", "2023-07-26"), "hiking 2026-": ("2026-09-16", "2026-11-30"),
        "cutting 2007-08": ("2007-09-18", "2008-12-16"), "cutting 2019-20": ("2019-07-31", "2020-03-15"), "cutting 2024-25": ("2024-09-18", "2025-12-10")}
for lab, (a, b) in FULL.items():
    ia, ib = days.searchsorted(pd.Timestamp(a)) - 1, min(days.searchsorted(pd.Timestamp(b)), len(g) - 1)
    cyc.append({"event": "whole cycle: " + lab, "date": f"{a} to {b}", "cycle_gold_pct": round(100 * (g.iloc[ib] / g.iloc[ia] - 1), 1),
                "max_drawdown_in_cycle_pct": round(100 * (g.iloc[ia:ib + 1] / g.iloc[ia:ib + 1].cummax() - 1).min(), 1)})
CY = pd.DataFrame(cyc); CY.to_csv(f"{OUT}/hiking_cutting_cycles.csv", index=False)

# ---------------- 3. do Fed days start crashes?
r2 = 100 * (g / g.shift(2) - 1)                                                   # 2-day moves ending each day
fed_window = set()
for d0 in ev.day0:
    i0 = days.get_loc(d0); fed_window.update(days[i0:i0 + 2])
worst50 = r2.loc["2004":].nsmallest(50)
share_fed = np.mean([d in fed_window for d in worst50.index]); share_any = np.mean([d in fed_window for d in r2.loc["2004":].dropna().index])
best50 = r2.loc["2004":].nlargest(50); share_fed_best = np.mean([d in fed_window for d in best50.index])
q10 = base20.loc["2004":].quantile(.10)
crash20 = M.assign(big_fall_20=M.gold_0_20 < q10).groupby("surprise").big_fall_20.agg(["size", "mean"]).round(3)
crash20.loc["any day (base)"] = [len(base20.loc["2004":].dropna()), round((base20.loc["2004":] < q10).mean(), 3)]
hk = M.assign(big_fall_20=M.gold_0_20 < q10).groupby(["decision", "surprise"]).big_fall_20.agg(["size", "mean"]).round(3)
CR = {"share_of_50_worst_2day_falls_on_Fed_days": round(share_fed, 3), "share_of_all_days_that_are_Fed_days": round(share_any, 3),
      "share_of_50_best_2day_rises_on_Fed_days": round(share_fed_best, 3), "big_20day_fall_threshold_pct": round(q10, 2)}
worst_fed = [(d.date(), round(v, 1)) for d, v in worst50.items() if d in fed_window]
pd.Series(CR).to_csv(f"{OUT}/fed_days_and_crashes.csv"); crash20.to_csv(f"{OUT}/big_20day_fall_after_meetings_by_surprise.csv"); hk.to_csv(f"{OUT}/big_20day_fall_by_decision_surprise.csv")

# Stage 7 link: high crash score months, was there a hawkish meeting in the next month?
s7 = pd.read_csv("outputs/stage7/signal_test_monthly.csv"); s7["month"] = pd.PeriodIndex(s7.month, freq="M")
M["month"] = pd.PeriodIndex(pd.to_datetime(M.date), freq="M")
hawk_m = set(M.loc[M.surprise == "hawkish", "month"]); dove_m = set(M.loc[M.surprise == "dovish", "month"])
s7["next_meeting"] = [("hawkish" if (m + 1) in hawk_m else "dovish" if (m + 1) in dove_m else "in line / none") for m in s7.month]
LINK = s7.assign(high=s7.crash_score >= 3).groupby(["high", "next_meeting"]).big_fall.agg(["size", "mean"]).round(3)
LINK.to_csv(f"{OUT}/crash_score_x_next_fed_meeting.csv")

# ---------------- 4. December 2026 scenarios (matrix applied to end-Nov floor/ceiling)
lb = pd.read_csv("outputs/stage7/latest_bounds_nov2026.csv", index_col=0)
px = 3665.8
def cell(dec, sur):
    x = M[(M.decision == dec) & (M.surprise == sur)]
    return len(x), x.gold_0_1.mean(), (x.gold_0_1 < 0).mean(), x.gold_0_20.mean()
dec_rows = []
for lab, dec, sur in [("Hike, in line with expectations", "hike", "in line"), ("Hike + hawkish guidance (more hikes)", "hike", "hawkish"),
                      ("Hike + dovish guidance (pause signalled)", "hike", "dovish"), ("Surprise hold (no hike)", "hold", "dovish")]:
    n, m2, neg, m20 = cell(dec, sur)
    dec_rows.append({"December 2026 outcome": lab, "past meetings like this": n, "avg gold move, 2 days (%)": round(m2, 2),
                     "share of times gold fell (2 days)": round(neg, 2), "avg gold move, 20 days (%)": round(m20, 2),
                     "1-in-20 low next month ($)": round(px * (1 + (lb.loc["1m 1-in-20 low", "move_pct"] + m2) / 100)),
                     "1-in-20 high next month ($)": round(px * (1 + (lb.loc["1m 1-in-20 high", "move_pct"] + m2) / 100))})
DEC = pd.DataFrame(dec_rows); DEC.to_csv(f"{OUT}/december_2026_scenarios.csv", index=False)

# ---------------- charts
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), dpi=200, sharey=True)
for ax, keys, ttl in [(axs[0], [k for k in paths if "hike" in k], "Gold around the first Fed hike"),
                      (axs[1], [k for k in paths if "cut" in k], "Gold around the first Fed cut")]:
    for k, c in zip(keys, ["#8a8984", "#2a78d6", "#eb6834", "#1baf7a"]):
        ax.plot(paths[k].index, paths[k].values, lw=1.8, color=c, label=k.split(" ", 2)[-1])
    ax.axvline(0, color="#1f1f1e", ls="--", lw=1); ax.axhline(0, color="#999", lw=0.8)
    ax.set_xlabel("trading days from the decision"); ax.set_title(ttl, loc="left", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
axs[0].set_ylabel("gold, % vs the day before the decision")
fig.tight_layout(); fig.savefig(f"{OUT}/first_hike_first_cut_paths.png", bbox_inches="tight", facecolor="white")

fig, ax = plt.subplots(figsize=(10, 4.6), dpi=200)
order = [("hike", "dovish"), ("hike", "in line"), ("hike", "hawkish"), ("hold", "dovish"), ("hold", "in line"), ("hold", "hawkish"),
         ("cut", "dovish"), ("cut", "in line"), ("cut", "hawkish")]
vals = [MAT.loc[o, "avg_gold_2day_pct"] if o in MAT.index else np.nan for o in order]
ns_ = [int(MAT.loc[o, "meetings"]) if o in MAT.index else 0 for o in order]
cols = ["#2a78d6" if v >= 0 else "#eb6834" for v in vals]
ax.bar(range(len(order)), vals, color=cols, width=0.65)
for i, (v, n) in enumerate(zip(vals, ns_)):
    if pd.notna(v): ax.text(i, v + (0.08 if v >= 0 else -0.18), f"{v:+.2f}%\n(n={n})", ha="center", fontsize=7.5)
ax.set_xticks(range(len(order))); ax.set_xticklabels([f"{d}\n{s}" for d, s in order], fontsize=8)
ax.axhline(0, color="#999", lw=0.8); ax.set_ylabel("average gold move over 2 days (%)"); ax.set_ylim(-1.35, 2.6)
ax.set_title("Gold's reaction to Fed decisions, by decision and surprise (2004–2026)", loc="left", fontsize=11, fontweight="bold")
for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
fig.text(0.01, -0.03, "Surprise = 2-year Treasury yield change on the day: hawkish > +5 bp, dovish < -5 bp. COMEX futures, close before to close the day after.", fontsize=8, color="#555")
fig.savefig(f"{OUT}/scenario_matrix.png", bbox_inches="tight", facecolor="white")

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("decisions:", M.decision.value_counts().to_dict(), "surprises:", M.surprise.value_counts().to_dict())
print(MAT.to_string()); print(REG.to_string()); print(CY.to_string(index=False))
print(CR); print("Fed-day worst 2-day falls:", worst_fed); print(crash20.to_string()); print(hk.to_string()); print(LINK.to_string()); print(DEC.to_string(index=False))
print(M[M.date.astype(str) >= "2026-01-01"].round(2).to_string(index=False))
