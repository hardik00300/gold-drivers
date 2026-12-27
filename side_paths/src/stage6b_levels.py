"""
Stage 6B (Amendment 5, docs/preregistration.md section 16): support, resistance and breakout signals.
Run from project root:  python side_paths/src/stage6b_levels.py      (needs data/raw/yahoo_gold_futures_long.csv from get_data.py)
Outcome: gold futures month-end close higher 3 months later. Signals T1-T5 at month end.
Confirmation sample Aug 2001 - Sep 2009 (never looked at). 2010-19 and 2020-26 reported for the same-sign rule.
Moving-block bootstrap (6-month blocks, 5,000 draws); Holm across the five signals.
Outputs: side_paths/outputs/stage6b/
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW, OUT = "data/raw", "side_paths/outputs/stage6b"; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(16)
SIG = {"T1 trend: above 10-month average": "two", "T2 momentum: up over 12 months": "two",
       "T3 near support: <3% above 6-month low": "pos", "T4 near resistance: within 1% of 12-month high": "pos",
       "T5 breakout: above previous 12-month high": "pos"}


def signals(file):
    g = pd.read_csv(f"{RAW}/{file}", parse_dates=["date"]).set_index("date").close.astype(float).dropna().sort_index()
    me = g.groupby(g.index.to_period("M")).last()
    end = lambda p: p.to_timestamp(how="end")
    lo6 = pd.Series({p: g[(g.index > end(p - 6)) & (g.index <= end(p))].min() for p in me.index})
    hi12 = pd.Series({p: g[(g.index > end(p - 12)) & (g.index <= end(p))].max() for p in me.index})
    hi12_prev = pd.Series({p: g[(g.index > end(p - 13)) & (g.index <= end(p - 1))].max() for p in me.index})
    full = pd.Series({p: g.index.min() <= end(p - 13) for p in me.index})        # 12 full months before t
    d = pd.DataFrame({"close": me, "fwd3": 100 * np.log(me.shift(-3) / me)})
    d["up"] = (d.fwd3 > 0).astype(float).where(d.fwd3.notna())
    k = list(SIG)
    d[k[0]] = me > me.rolling(10).mean()
    d[k[1]] = np.log(me / me.shift(12)) > 0
    d[k[2]] = me / lo6 - 1 < 0.03
    d[k[3]] = me / hi12 - 1 > -0.01
    d[k[4]] = me > hi12_prev
    return d[full & d.up.notna()]


def boot_diff(on, y, B=5000, L=6):
    n = len(y); st = np.arange(n - L + 1); out = np.empty(B)
    for b in range(B):
        idx = np.concatenate([np.arange(s, s + L) for s in rng.choice(st, int(np.ceil(n / L)))])[:n]
        o, yy = on[idx], y[idx]
        out[b] = yy[o].mean() - yy[~o].mean() if o.any() and (~o).any() else np.nan
    return out[~np.isnan(out)]


fut = signals("yahoo_gold_futures_long.csv")
PER = {"2001-09 (confirmation)": ("2001-08", "2009-09"), "2010-19": ("2010-01", "2019-09"), "2020-26": ("2020-01", "2026-07")}
rows = []
for per, (a, b) in PER.items():
    d = fut.loc[a:b]
    for s, side in SIG.items():
        on, y = d[s].values.astype(bool), d.up.values
        diff = y[on].mean() - y[~on].mean()
        r = {"period": per, "signal": s, "months": len(d), "months_on": int(on.sum()),
             "P_up_on": round(y[on].mean(), 3), "P_up_off": round(y[~on].mean(), 3), "difference": round(diff, 3),
             "avg_3m_ret_on": round(d.fwd3[on].mean(), 2), "avg_3m_ret_off": round(d.fwd3[~on].mean(), 2)}
        if per.startswith("2001"):
            bd = boot_diff(on, y)
            r["p_raw"] = float((bd <= 0).mean()) if side == "pos" else float(min(1, 2 * min((bd <= 0).mean(), (bd >= 0).mean())))
            r["ci90_low"], r["ci90_high"] = np.round(np.percentile(bd, [5, 95]), 3)
            no = slice(0, None, 3)
            r["nonoverlap_difference"] = round(y[no][on[no]].mean() - y[no][~on[no]].mean(), 3) if on[no].any() else np.nan
        rows.append(r)
R = pd.DataFrame(rows)

# Holm on the confirmation sample
c = R[R.period.str.startswith("2001")].copy().sort_values("p_raw")
m_ = len(c); adj, run = [], 0
for i, p in enumerate(c.p_raw):
    run = max(run, min(1, (m_ - i) * p)); adj.append(run)
c["p_holm"] = np.round(adj, 4)
R = R.merge(c[["signal", "p_holm"]].assign(period="2001-09 (confirmation)"), on=["period", "signal"], how="left")
signs = R.pivot(index="signal", columns="period", values="difference")
verdict = []
for s in SIG:
    cr = R[(R.period.str.startswith("2001")) & (R.signal == s)].iloc[0]
    same = np.sign(signs.loc[s]).nunique() == 1
    ok = (cr.p_holm < 0.10) and same and (cr.months_on >= 10)
    verdict.append({"signal": s, "confirmation_diff": cr.difference, "p_holm": cr.p_holm, "months_on": cr.months_on,
                    "same_sign_all_3_periods": bool(same), "CONFIRMED": bool(ok)})
V = pd.DataFrame(verdict)
R.to_csv(f"{OUT}/signal_results.csv", index=False); V.to_csv(f"{OUT}/signal_verdicts.csv", index=False)

# GLD agreement check (from Nov 2005)
gld = signals("yahoo_gld_long.csv")
j = fut.join(gld[list(SIG)], rsuffix="_gld", how="inner")
agree = {s: round(float((j[s] == j[s + "_gld"]).mean()), 3) for s in SIG}
pd.Series(agree).to_csv(f"{OUT}/gld_vs_futures_signal_agreement.csv")

# chart: P(up 3m) on vs off, per signal and period
fig, axs = plt.subplots(1, 3, figsize=(13, 4.6), dpi=200, sharey=True)
for ax, per in zip(axs, PER):
    s_ = R[R.period == per].set_index("signal").loc[list(SIG)]
    yy = np.arange(len(SIG))
    ax.barh(yy + 0.18, s_.P_up_on, height=0.34, color="#2a78d6", label="signal on")
    ax.barh(yy - 0.18, s_.P_up_off, height=0.34, color="#c9c7bf", label="signal off")
    for i, (o, n) in enumerate(zip(s_.P_up_on, s_.months_on)):
        ax.text(o + 0.01, i + 0.18, f"{o:.0%} (n={n})", va="center", fontsize=7)
    ax.set_yticks(yy); ax.set_yticklabels(["T1 trend", "T2 momentum", "T3 near support", "T4 near resistance", "T5 breakout"], fontsize=8); ax.invert_yaxis()
    ax.set_xlim(0, 1.05); ax.set_title(per, loc="left", fontsize=10, fontweight="bold"); ax.set_xlabel("chance gold higher 3 months later")
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
axs[2].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
fig.suptitle("Do support, resistance and breakout levels help? (COMEX gold, month-end signals)", x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(); fig.savefig(f"{OUT}/signals_by_period.png", bbox_inches="tight", facecolor="white")

pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
print(R.to_string(index=False)); print("\nVerdicts:"); print(V.to_string(index=False)); print("\nGLD agreement:", agree)
