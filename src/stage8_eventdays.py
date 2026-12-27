"""
Stage 8 (Amendment 8, docs/preregistration.md section 19): do rates move gold causally? Fed and CPI days. Tests H8.
Run from project root:  python src/stage8_eventdays.py
Daily, 2010-01 to 2026-10. Gold = GLD close (4 pm ET, after the 2 pm FOMC statement). Rates = DFII10, DGS2 daily change (bp).
Method 1: OLS of gold's return on rate and dollar changes, event days only (HC1 errors).
Method 2: Rigobon (2003) identification through heteroskedasticity:
    effect = [cov(gold, rate)_event - cov(gold, rate)_other] / [var(rate)_event - var(rate)_other]
    90% interval: bootstrap, event days resampled individually, other days in 20-day blocks.
Outputs: outputs/stage8/
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW, OUT = "data/raw", "outputs/stage8"; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(19)
rd = lambda f, c: pd.read_csv(f"{RAW}/{f}", na_values=".", parse_dates=["date"]).set_index("date")[c].astype(float)
g = rd("yahoo_gld_long.csv", "close")
D = pd.DataFrame({"gold": 100 * np.log(g).diff()})
D["ry"] = 100 * rd("fred_DFII10.csv", "DFII10").diff()
D["y2"] = 100 * rd("fred_DGS2.csv", "DGS2").diff()
D["usd"] = 100 * np.log(rd("fred_DTWEXBGS.csv", "DTWEXBGS")).diff()
D = D.loc["2010-01-01":"2026-10-31"].dropna()

ev = pd.read_csv(f"{RAW}/manual_event_dates.csv", parse_dates=["date"])
def to_trading(d):                                   # weekend announcements -> next trading day
    i = D.index.searchsorted(d); return D.index[i] if i < len(D) else pd.NaT
ev["day"] = ev.date.map(to_trading)
D["fomc"] = D.index.isin(ev.loc[ev.event == "FOMC", "day"])
D["cpi"] = D.index.isin(ev.loc[ev.event == "CPI", "day"])
D["event"] = D.fomc | D.cpi
D["regime"] = np.where(D.index >= "2022-01-01", "2022-26", "2010-21")


def rigobon(e, o, x):
    ve, vo = e[x].var(), o[x].var()
    return (e.gold.cov(e[x]) - o.gold.cov(o[x])) / (ve - vo), ve / vo


def boot(e, o, x, B=4000, L=20):
    out = np.empty(B); ne, no = len(e), len(o); st = np.arange(no - L + 1)
    E_, O_ = e[["gold", x]].values, o[["gold", x]].values
    for b in range(B):
        ee = E_[rng.integers(0, ne, ne)]
        oi = np.concatenate([np.arange(s, s + L) for s in rng.choice(st, int(np.ceil(no / L)))])[:no]; oo = O_[oi]
        ce, co = np.cov(ee.T), np.cov(oo.T)
        out[b] = (ce[0, 1] - co[0, 1]) / (ce[1, 1] - co[1, 1])
    return out


rows, boots = [], {}
for x, xl in [("ry", "10y real yield"), ("y2", "2y yield")]:
    for evname, mask in [("FOMC + CPI days", "event"), ("FOMC days", "fomc"), ("CPI days", "cpi")]:
        for reg in ["2010-21", "2022-26"]:
            s = D[D.regime == reg]; e, o = s[s[mask]], s[~s.event]
            m1 = sm.OLS(e.gold, sm.add_constant(e[[x, "usd"]])).fit(cov_type="HC1")
            m0 = sm.OLS(o.gold, sm.add_constant(o[[x, "usd"]])).fit(cov_type="HC1")
            b, ratio = rigobon(e, o, x)
            bb = boot(e, o, x); boots[(x, evname, reg)] = bb
            rows.append({"rate": xl, "events": evname, "regime": reg, "event_days": len(e), "other_days": len(o),
                         "var_ratio_event_vs_other": round(ratio, 2),
                         "OLS_event_days_per_10bp": round(10 * m1.params[x], 3), "OLS_p": round(m1.pvalues[x], 4),
                         "OLS_other_days_per_10bp": round(10 * m0.params[x], 3),
                         "Rigobon_per_10bp": round(10 * b, 3),
                         "Rigobon_ci90_low": round(10 * np.percentile(bb, 5), 3), "Rigobon_ci90_high": round(10 * np.percentile(bb, 95), 3)})
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/event_day_effects.csv", index=False)

# H8 (main spec: real yield, FOMC + CPI days)
b1, b2 = boots[("ry", "FOMC + CPI days", "2010-21")], boots[("ry", "FOMC + CPI days", "2022-26")]
n = min(len(b1), len(b2)); diff = b2[:n] - b1[:n]          # independent bootstrap draws -> difference distribution
main = R[(R.rate == "10y real yield") & (R.events == "FOMC + CPI days")].set_index("regime")
h8 = {"causal_2010_21": bool(main.loc["2010-21", "Rigobon_ci90_high"] < 0),
      "effect_2010_21_per_10bp": main.loc["2010-21", "Rigobon_per_10bp"], "effect_2022_26_per_10bp": main.loc["2022-26", "Rigobon_per_10bp"],
      "difference_per_10bp": round(10 * (np.median(b2) - np.median(b1)), 3),
      "difference_ci90": (round(10 * np.percentile(diff, 5), 3), round(10 * np.percentile(diff, 95), 3)),
      "smaller_after_2022": bool(np.percentile(diff, 5) > 0)}
h8["H8_supported"] = h8["causal_2010_21"] and h8["smaller_after_2022"]
pd.Series(h8).to_csv(f"{OUT}/h8_result.csv")

# yearly Rigobon effect (descriptive)
yr = []
for y, s in D.groupby(D.index.year):
    e, o = s[s.event], s[~s.event]
    if len(e) >= 15:
        yr.append({"year": y, "event_days": len(e), "Rigobon_per_10bp": 10 * rigobon(e, o, "ry")[0],
                   "OLS_event_per_10bp": 10 * sm.OLS(e.gold, sm.add_constant(e[["ry", "usd"]])).fit().params.ry})
Y = pd.DataFrame(yr).round(3); Y.to_csv(f"{OUT}/yearly_effects.csv", index=False)

fig, ax = plt.subplots(figsize=(10, 4.5), dpi=200)
ax.bar(Y.year, Y.OLS_event_per_10bp, color="#2a78d6", width=0.6, label="event-day effect per +10 bp real yield (OLS)")
ax.axhline(0, color="#999", lw=0.8); ax.axvline(2021.5, color="#1f1f1e", ls="--", lw=1)
ax.set_ylabel("% gold move on the day"); ax.set_xticks(Y.year); ax.tick_params(axis="x", labelsize=8)
ax.set_title("How much gold moves when real yields jump 10 bp on Fed and CPI days", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=8, loc="lower left")
fig.text(0.01, -0.03, "Bars: gold's move per +10 bp real-yield change on Fed and CPI days, controlling for the dollar. Pooled causal (Rigobon) estimate: 2010-21 -1.15%, 2022-26 -0.97% per 10 bp.", fontsize=8, color="#555")
for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
fig.savefig(f"{OUT}/event_day_effect_by_year.png", bbox_inches="tight", facecolor="white")

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(R.to_string(index=False)); print("\nH8:", h8); print(Y.to_string(index=False))
