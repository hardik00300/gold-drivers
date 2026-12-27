"""
Stage 13: final check of the main claims (docs/preregistration.md section 25). Post hoc: written after all results were seen.
Run from project root (after stages 2b, 2_checks, 7):  python src/stage13_final_check.py      (about 3 minutes)
Why: HAC error bars are too narrow in small samples (13-19 quarters, 10 months). Each claim is retested with
  wild  = wild bootstrap with the null imposed (signs flipped in blocks of 1, 2 and 4 periods; the largest p is kept)
  sim   = data simulated without any effect (AR(1), own variance per period), same HAC test applied
Outputs: outputs/stage13/ checks.csv, buyer_shift.csv, buyer_model.csv, fed_day_followthrough.csv
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

OUT = "outputs/stage13"; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(13); B = 3000
P = lambda s: pd.Period(s, "M")
hac = lambda n: int(np.floor(4 * (n / 100) ** (2 / 9)))
C = []
def add(claim, original, harder, verdict): C.append(dict(claim=claim, original=original, harder_test=harder, verdict=verdict))


def wald(y, X, k):
    """HAC Wald statistic for the last k columns of X."""
    n = len(y); XX = np.linalg.inv(X.T @ X); b = XX @ X.T @ y; u = X * (y - X @ b)[:, None]; S = u.T @ u; L = hac(n)
    for l in range(1, L + 1):
        G = u[l:].T @ u[:-l]; S += (1 - l / (L + 1)) * (G + G.T)
    V = XX @ S @ XX; c = b[-k:]
    return float(c @ np.linalg.solve(V[-k:, -k:], c)), b


def robust_p(y, X, k, grp):
    y, X, grp = np.asarray(y, float), np.asarray(X, float), np.asarray(grp); n = len(y)
    w, _ = wald(y, X, k); X0 = X[:, :-k]; f = X0 @ np.linalg.lstsq(X0, y, rcond=None)[0]; e = y - f
    out = {"p_original": stats.chi2.sf(w, k)}
    out["p_wild"] = max((1 + sum(wald(f + e * np.repeat(rng.choice([-1, 1], n // b + 1), b)[:n], X, k)[0] >= w for _ in range(B))) / (B + 1) for b in (1, 2, 4))
    rho = np.corrcoef(e[1:], e[:-1])[0, 1]; inn = np.r_[e[0], e[1:] - rho * e[:-1]]; sd = np.array([inn[grp == g].std() for g in grp]); c = 0
    for _ in range(B):
        z = rng.normal(0, sd); u = z.copy()
        for t in range(1, n): u[t] = rho * u[t - 1] + z[t]
        c += wald(f + u, X, k)[0] >= w
    out["p_sim"] = (c + 1) / (B + 1)
    return {a: round(float(v), 4) for a, v in out.items()}


# ---------- 1. the 2022 break (month-end and monthly average)
for nm, f in (("monthly average", "gold_monthly"), ("month-end", "gold_monthend")):
    e = pd.read_csv(f"data/processed/{f}.csv", index_col=0); e.index = pd.PeriodIndex(e.index, freq="M")
    d = e.loc["2010-01":"2026-10", ["gold_ret", "C1_real10", "C3_usd"]].dropna(); post = (d.index >= P("2022-01")).astype(float); o = np.ones(len(d))
    X = np.column_stack([o, d.C1_real10, d.C3_usd, post, d.C1_real10 * post, d.C3_usd * post]); r = robust_p(d.gold_ret, X, 3, post)
    add(f"Gold's rules changed in 2022 ({nm})", r["p_original"], f"wild {r['p_wild']}, simulated {r['p_sim']}", "holds" if max(r["p_wild"], r["p_sim"]) < .05 else "weaker")
m = e.copy()                                                                   # month-end data

# ---------- 2. the 2026 shift
s = pd.DataFrame({"g": m.gold_ret, "ry": m.C1_real10, "usd": m.C3_usd}).loc["2022-01":"2026-10"].dropna(); y26 = (s.index.year == 2026).astype(float)
design = lambda t, D: np.column_stack([np.ones(len(t)), t.ry, t.usd, D, t.ry * D, t.usd * D])
r = robust_p(s.g, design(s, y26), 3, y26)
pre = s.loc[:"2025-12"]; pl = [stats.chi2.sf(wald(pre.g.values, design(pre, ((np.arange(48) >= k) & (np.arange(48) < k + 10)).astype(float)), 3)[0], 3) for k in range(39)]
add("The 2022 rules broke down again in 2026", r["p_original"], f"wild {r['p_wild']}, simulated {r['p_sim']}; the same test 'finds' a break in {np.mean(np.array(pl) < .05):.0%} of random 10-month windows in 2022-25",
    "holds" if max(r["p_wild"], r["p_sim"]) < .05 else "not established")

# ---------- 3. did buyers change how they react to price (H5)
q = pd.read_csv("outputs/stage2b/quarterly_data.csv", index_col=0); q.index = pd.PeriodIndex(q.index, freq="Q")
q["dd"] = 100 * (q.price / q.price.rolling(4, min_periods=4).max() - 1); q["post"] = (q.index >= pd.Period("2022Q1", freq="Q")).astype(float)
src = pd.read_csv("outputs/stage2_checks/B_cb_sources_quarterly.csv", index_col=0); src.index = pd.PeriodIndex(src.index, freq="Q")
Y = {f"Central banks: {c}": src[c] - src[c].shift(1).rolling(4, min_periods=4).mean() for c in src}
Y |= {l: 100 * q[c] for c, l in (("etf_west", "Western ETFs"), ("etf_asia", "Asian ETFs"), ("bar_coin", "Bar & coin"), ("jewellery", "Jewellery"))}
R = []
for lab, v in Y.items():
    d = pd.DataFrame({"y": v, "ret": q.gold_ret, "dd": q.dd, "post": q.post}).dropna(); d = d[d.index.year >= 2011]
    a, h, o = (d.ret + d.dd) / 2, (d.ret - d.dd) / 2, np.ones(len(d))          # a carries the total effect of a 5% fall from the high
    joint = robust_p(d.y, np.column_stack([o, d.ret, d.dd, d.post, d.ret * d.post, d.dd * d.post]), 2, d.post)
    Xt = np.column_stack([o, a, h, d.post, h * d.post, a * d.post]); tot = robust_p(d.y, Xt, 1, d.post); b = wald(d.y.values, Xt, 1)[1]
    R.append({"buyer": lab, "quarters_after_2022": int(d.post.sum()), "t_per_5pct_fall_before": round(-5 * b[1], 1), "t_per_5pct_fall_after": round(-5 * (b[1] + b[5]), 1),
              **{f"joint_{k}": v for k, v in joint.items()}, **{f"total_{k}": v for k, v in tot.items()}})
R = pd.DataFrame(R); R.to_csv(f"{OUT}/buyer_shift.csv", index=False)
for _, x in R.iterrows():
    w, z = x.total_p_wild, x.total_p_sim
    add(f"{x.buyer}: reaction to a 5% fall changed in 2022 ({x.t_per_5pct_fall_before:+.0f} t to {x.t_per_5pct_fall_after:+.0f} t)", x.joint_p_original,
        f"size of the reaction: wild {w}, simulated {z}", "holds" if max(w, z) < .05 else ("suggestive" if min(w, z) < .05 else "not established"))

# ---------- 4. does the buyer model beat chance?
XS = ["real_yield", "dollar", "etf_west", "etf_asia", "bar_coin", "cb", "jewellery"]; D = q.dropna(subset=["gold_ret"] + XS); R4 = []
r2 = lambda y, X: 1 - ((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2).sum() / ((y - y.mean()) ** 2).sum()
def loo(y, X):
    e = []; b = []
    for i in range(len(y)):
        k = np.arange(len(y)) != i; e.append(y[i] - X[i] @ np.linalg.lstsq(X[k], y[k], rcond=None)[0]); b.append(y[i] - y[k].mean())
    return 1 - (np.array(e) ** 2).sum() / (np.array(b) ** 2).sum()
for lab, t in (("2011-21", D[D.post == 0]), ("2022-26", D[D.post == 1])):
    y = t.gold_ret.values; n = len(t); A = np.column_stack([np.ones(n), t[XS[:2]]]); K = t[XS[2:]].values; X = np.column_stack([A, K]); full = r2(y, X)
    null = np.array([r2(y, np.column_stack([A, K[rng.permutation(n)]])) for _ in range(5000)])
    R4.append({"period": lab, "quarters": n, "r2_rates_dollar": round(r2(y, A), 2), "r2_with_buyers": round(full, 2), "adjusted_r2": round(1 - (1 - full) * (n - 1) / (n - 8), 2),
               "r2_with_shuffled_buyers_median": round(np.median(null), 2), "p_vs_shuffled": round((1 + (null >= full).sum()) / 5001, 4),
               "leave_one_out_r2_rates_dollar": round(loo(y, A), 2), "leave_one_out_r2_with_buyers": round(loo(y, X), 2)})
R4 = pd.DataFrame(R4); R4.to_csv(f"{OUT}/buyer_model.csv", index=False); z = R4.iloc[1]
add("After 2022, buyers explain gold's quarterly moves (87% vs 29%)", "R2 only", f"shuffled buyers give {z.r2_with_shuffled_buyers_median:.0%} by luck, p = {z.p_vs_shuffled}; adjusted {z.adjusted_r2:.0%}; left-out quarters {z.leave_one_out_r2_with_buyers:.0%} vs {z.leave_one_out_r2_rates_dollar:.0%}", "holds (quote the lower figures too)")
a, b = D[D.post == 0].lvl_cb, D[D.post == 1].lvl_cb
add(f"Central banks roughly doubled their buying after 2022 ({a.mean():.0f} t to {b.mean():.0f} t a quarter)", "averages", f"rank test p = {stats.mannwhitneyu(a, b).pvalue:.5f}", "holds")

# ---------- 5. do Fed-day moves fade within a month after 2022?
rd = lambda f, c: pd.read_csv(f"data/raw/{f}", na_values=".", parse_dates=["date"]).set_index("date")[c].astype(float).dropna()
L = 100 * np.log(rd("yahoo_gld_long.csv", "close")); dy = 100 * rd("fred_DFII10_long.csv", "DFII10").diff()
ev = pd.read_csv("data/raw/manual_event_dates.csv", parse_dates=["date"]); R5 = []; HZ = (0, 5, 10, 20)
sl = lambda t, h: 10 * np.polyfit(t.s, t[h], 1)[0]
for kind in ("FOMC", "CPI"):
    r = []
    for x in sorted(set(ev[ev.event == kind].date)):
        i = L.index.searchsorted(x)
        if x >= pd.Timestamp("2010-01-01") and i + 20 < len(L) and L.index[i] in dy.index: r.append([L.index[i], dy[L.index[i]]] + [L.iloc[i + h] - L.iloc[i - 1] for h in HZ])
    r = pd.DataFrame(r, columns=["d", "s", *HZ]); a, b = r[r.d < "2022"], r[r.d >= "2022"]
    for h in HZ:
        diff = sl(b, h) - sl(a, h); perm = []
        for _ in range(B):
            k = rng.permutation(len(r)) < len(b); perm.append(sl(r[k], h) - sl(r[~k], h))
        R5.append({"event": kind, "trading_days_after": h, "events_2010_21": len(a), "events_2022_26": len(b), "gold_per_10bp_2010_21": round(sl(a, h), 2), "gold_per_10bp_2022_26": round(sl(b, h), 2),
                   "p_difference": round(np.mean(np.abs(perm) >= abs(diff)), 3), "gold_per_10bp_2023_26": round(sl(b[b.d >= "2023"], h), 2)})
R5 = pd.DataFrame(R5); R5.to_csv(f"{OUT}/fed_day_followthrough.csv", index=False); z = R5[(R5.event == "FOMC") & (R5.trading_days_after == 20)].iloc[0]
add("Since 2022 a Fed-day yield shock fades within the month", "never tested", f"20 days after: {z.gold_per_10bp_2010_21}% before vs {z.gold_per_10bp_2022_26}% after (p = {z.p_difference}); without 2022 it is {z.gold_per_10bp_2023_26}%; no such pattern after CPI days. Who absorbs it is not tested", "suggestive")

# ---------- 6. Fed cuts and big falls; crash score in two halves
add("A Fed cut stops crashes (0 of 14 cut months had a big fall)", "0 of 14", f"at the usual 12% rate this happens by luck {0.88 ** 14:.0%} of the time", "not established")
S = pd.read_csv("outputs/stage7/signal_test_monthly.csv"); S["month"] = pd.PeriodIndex(S.month, freq="M"); S = S[["month", "big_fall", "crash_score"]].dropna()
def auc(t): p, n = t[t.big_fall == 1].crash_score.values, t[t.big_fall == 0].crash_score.values; return (np.greater.outer(p, n) + .5 * np.equal.outer(p, n)).mean()
h1, h2 = S[S.month < P("2018-01")], S[S.month >= P("2018-01")]
add("The crash score ranks risky months (AUC 0.70)", round(auc(S), 2), f"2010-17: {auc(h1):.2f} ({int(h1.big_fall.sum())} falls); 2018-26: {auc(h2):.2f} ({int(h2.big_fall.sum())} falls)", "holds, small sample")

# ---------- 7. second review (27 Dec 2026): break selection, weak out-of-sample fit, India without the duty months, crash score base rate
bt = pd.read_csv("outputs/stage2a/break_tests_summary.csv")
add("One break, at the end of 2021", "BIC picks it in the main model", f"BIC picks a break in {int((bt.breaks_bic > 0).sum())} of 4 models; the sup-F test, which searches over all dates, finds one in {int((bt.supF_hac_p < .05).sum())} of 4, all between {bt.supF_hac_date.min()} and {bt.supF_hac_date.max()}", "holds; BIC is stricter")
a = pd.read_csv("data/processed/gold_monthly.csv", index_col=0); tr, te = a.loc["2010-01":"2019-12"], a.loc["2020-01":"2026-10"]
b1, b0 = np.polyfit(tr.C1_real10, tr.gold_ret, 1); p, y = (b0 + b1 * te.C1_real10).values, te.gold_ret.values; mu = tr.gold_ret.mean()
f = lambda i: 1 - ((y[i] - p[i]) ** 2).sum() / ((y[i] - mu) ** 2).sum(); n = len(y)
bs = [f(np.concatenate([np.arange(k, k + 6) for k in rng.integers(0, n - 5, n // 6 + 1)])[:n]) for _ in range(5000)]; lo, hi = np.percentile(bs, [5, 95])
add("The real yield explains gold out-of-sample (H1)", round(f(np.arange(n)), 2), f"90% range {lo:.2f} to {hi:.2f}; direction right in {np.mean((p > 0) == (y > 0)):.0%} of months", "direction yes, size not reliably")
I = pd.read_csv("outputs/stage11/india_monthly.csv", index_col=0); xs = ["r_duty", "r_fx", "diwali", "akshaya", "r_world"]; I = I.dropna(subset=["dev"] + xs); tr, te = I[:"2019-12"], I["2020-01":]
b = np.linalg.lstsq(np.column_stack([np.ones(len(tr)), tr[xs]]), tr.dev, rcond=None)[0]
g = lambda t: 1 - ((t.dev - np.column_stack([np.ones(len(t)), t[xs]]) @ b) ** 2).sum() / ((t.dev - tr.dev.mean()) ** 2).sum(); calm = te[te.r_duty.abs() < .05]
add("India-specific factors explain India's price gap (H4)", round(g(te), 2), f"without the {len(te) - len(calm)} months in which duty changed: {g(calm):.2f}", "holds for duty; little else")
hs = S.crash_score >= 2
add("Crash score of 2 or more before big falls", f"{int(hs[S.big_fall == 1].sum())} of {int(S.big_fall.sum())} big falls", f"{hs[S.big_fall == 0].mean():.0%} of other months had it too", "raises the odds, many false alarms")

T = pd.DataFrame(C); T.to_csv(f"{OUT}/checks.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 140); print(T.to_string(index=False)); print(R.to_string(index=False)); print(R4.T); print(R5.to_string(index=False))
