"""
Stage 12 backtest (Amendment 13, docs/preregistration.md section 24): combined monthly forecast. Tests H9.
Run from project root:  python src/stage12_backtest.py
Reuses the Stage 7 factors and crash score. Each month uses only data up to that month. Outputs: outputs/stage12/
"""
import os, runpy, io, contextlib
import numpy as np
import pandas as pd
import statsmodels.api as sm

OUT = "outputs/stage12"; os.makedirs(OUT, exist_ok=True)
os.environ["GOLD_STAGE7_OUT"] = f"{OUT}/_work"                      # keep the original Stage 7 results untouched
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path("src/stage7_extremes.py", run_name="stage7")
P, r1, vol, zones, score_at, FAC, NOW = (ns[k] for k in ("P", "r1", "vol", "zones", "score_at", "FAC", "NOW"))
rng = np.random.default_rng(24)
Q = np.array([.05, .10, .25, .50, .75, .90, .95])
prev = P.shift(1)
r1 = r1.loc["2000-09":]

# crash score each month, built only from what was known then
rows = []
for t in pd.period_range("2005-01", NOW, freq="M"):
    h = r1.loc[:t].dropna(); z = zones(prev.loc[h.nsmallest(10).index, FAC]); s, n = score_at(t, z)
    rows.append((t, s, n))
SC = pd.DataFrame(rows, columns=["month", "score", "factors"]).set_index("month")
nxt = r1.shift(-1)                                                     # return in the month after t
zr = (r1 / vol.shift(1))                                               # move / volatility before it


def quants(t):
    h = r1.loc[:t].dropna(); hz = zr.loc[:t].dropna()
    past = SC.loc[:t - 1]; g = (SC.score[t] >= 2)
    same = nxt.reindex(past.index[(past.score >= 2) == g]).dropna()    # outcomes already known at t
    samez = (nxt / vol).reindex(past.index[(past.score >= 2) == g]).dropna()
    def wq(all_, sub):
        if len(sub) < 12: return np.quantile(all_, Q)
        v = np.r_[all_, sub]; w = np.r_[np.full(len(all_), .5 / len(all_)), np.full(len(sub), .5 / len(sub))]
        o = np.argsort(v); c = np.cumsum(w[o]) - w[o] / 2
        return np.interp(Q, c, v[o])
    return {"R0": np.quantile(h, Q), "R1": wq(h.values, same.values), "R2": np.quantile(hz, Q) * vol[t], "R3": wq(hz.values, samez.values) * vol[t]}


T = pd.period_range("2011-12", "2026-10", freq="M")                    # forecasts for Jan 2012 - Nov 2026
pred = {k: [] for k in ("R0", "R1", "R2", "R3")}; pf = []
for t in T:
    q = quants(t)
    for k in pred: pred[k].append(q[k])
    h = r1.loc[:t].dropna(); y = float(nxt[t] < h.quantile(.10))
    # big falls so far, each judged by the threshold known at the time
    past = SC.loc[:t - 1].copy(); past["big"] = [float(nxt[u] < r1.loc[:u].dropna().quantile(.10)) for u in past.index]
    base = past.big.mean(); sub = past.big[past.score.clip(upper=3) == min(SC.score[t], 3)]
    pf.append({"month": t + 1, "score": SC.score[t], "p": (sub.sum() + 20 * base) / (len(sub) + 20), "base": base, "big_fall": y})
y = nxt.reindex(T).values
loss = {k: np.maximum(Q * (y[:, None] - np.array(v)), (Q - 1) * (y[:, None] - np.array(v))).mean(1) for k, v in pred.items()}


def boot(d, B=5000, L=6):
    n = len(d); st = np.arange(n - L + 1); o = []
    for _ in range(B):
        i = np.concatenate([np.arange(a, a + L) for a in rng.choice(st, int(np.ceil(n / L)))])[:n]; o.append(d[i].mean())
    return np.percentile(o, [5, 95])


res = []
for k in pred:
    v = np.array(pred[k]); d = loss["R0"] - loss[k]; lo, hi = boot(d) if k != "R0" else (0, 0)
    res.append({"version": k, "avg_loss": loss[k].mean(), "gain_vs_R0_pct": 100 * d.mean() / loss["R0"].mean(), "gain_ci90_low_pct": 100 * lo / loss["R0"].mean(),
                "gain_ci90_high_pct": 100 * hi / loss["R0"].mean(), "passes": bool(lo > 0), "inside_80pct_band": np.mean((y >= v[:, 1]) & (y <= v[:, 5])),
                "inside_90pct_band": np.mean((y >= v[:, 0]) & (y <= v[:, 6])), "below_90_band": np.mean(y < v[:, 0]), "above_90_band": np.mean(y > v[:, 6]),
                "avg_width_80": np.mean(v[:, 5] - v[:, 1])})
R = pd.DataFrame(res).round(3); R.to_csv(f"{OUT}/A_range_backtest.csv", index=False)
win = R[R.passes].sort_values("avg_loss").version.tolist(); RANGE = win[0] if win else "R0"
per = pd.DataFrame({k: loss[k] for k in loss}, index=T + 1).groupby(lambda m: "2012-19" if m.year < 2020 else "2020-26").mean().round(3)
pd.concat({k: pd.DataFrame(v, index=T + 1, columns=[f"q{int(100*a)}" for a in Q]) for k, v in pred.items()}, axis=1).assign(actual=y).round(2).to_csv(f"{OUT}/A_range_forecasts.csv")

F = pd.DataFrame(pf).set_index("month"); F.round(3).to_csv(f"{OUT}/B_big_fall_forecasts.csv")
bs = lambda p: (F.big_fall - p) ** 2
dB = (bs(F.base) - bs(F.p)).values; lo, hi = boot(dB); den = bs(F.base).mean()
B12 = {"months": len(F), "big_falls": int(F.big_fall.sum()), "actual_rate": F.big_fall.mean(), "Brier_skill": dB.mean() / den, "ci90_low": lo / den, "ci90_high": hi / den, "passes": bool(lo > 0)}
cal = F.groupby(F.score.clip(upper=3)).agg(months=("p", "size"), forecast=("p", "mean"), happened=("big_fall", "mean")).round(3)
pd.Series(B12).to_csv(f"{OUT}/B_big_fall_test.csv"); cal.to_csv(f"{OUT}/B_big_fall_calibration.csv")

# 12C scenario odds given the actual moves, rules refitted on past data each month
e = pd.read_csv("data/processed/gold_monthend.csv", index_col=0); e.index = pd.PeriodIndex(e.index, freq="M")
d = pd.DataFrame({"g": e.gold_ret, "ry": 100 * e.lvl_C1_real10.diff(), "usd": 100 * np.log(e.lvl_C3_usd).diff()}).dropna().loc["2010-01":]
def p_up(s, x):
    m = sm.OLS(s.g, sm.add_constant(s[["ry", "usd"]])).fit(); f = m.params["const"] + m.params.ry * x.ry + m.params.usd * x.usd
    return float((m.resid > -f).mean())
c = []
for t in d.loc["2023-01":].index:
    x = d.loc[t]; o, n = p_up(d.loc["2010":"2021"], x), p_up(d.loc["2022-01":t - 1], x)
    c.append({"month": t, "old": o, "new": n, "average": (o + n) / 2, "base": (d.g.loc[:t - 1] > 0).mean(), "up": float(x.g > 0)})
C = pd.DataFrame(c).set_index("month"); C.round(3).to_csv(f"{OUT}/C_scenario_odds.csv"); cr = []
for k in ("old", "new", "average"):
    b0 = (C.up - C.base) ** 2; dd = (b0 - (C.up - C[k]) ** 2).values; l, u = boot(dd)
    da = ((C.up - C.average) ** 2 - (C.up - C[k]) ** 2).values; l2, u2 = boot(da)
    cr.append({"rules": k, "months": len(C), "Brier_skill": dd.mean() / b0.mean(), "ci90_low": l / b0.mean(), "ci90_high": u / b0.mean(),
               "right_direction": ((C[k] > .5) == (C.up > .5)).mean(), "beats_average": bool(l2 > 0)})
CR = pd.DataFrame(cr).round(3); CR.to_csv(f"{OUT}/C_scenario_test.csv", index=False)
H9 = bool(win) or B12["passes"]
pd.Series({"range_version_used": RANGE, "big_fall_percent_shown": B12["passes"], "H9_supported": H9}).to_csv(f"{OUT}/h9_result.csv")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
if __name__ == "__main__":
    print(R.to_string(index=False)); print(per); print("\nBIG FALL", {k: round(v, 3) for k, v in B12.items()}); print(cal)
    print("\nSCENARIO"); print(CR.to_string(index=False)); print("\nused:", RANGE, "| H9:", H9)
    print("score now", SC.loc[NOW - 2:NOW]); print({k: v.round(1) for k, v in quants(NOW).items()}); print("d ends", d.index[-1], "vol", round(vol[NOW], 2))
