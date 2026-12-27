"""
Stage 2 Part B (Amendment 3, docs/preregistration.md section 14): who explains how much? Quarterly buyer model.
Run from project root:  python src/stage2b_buyers.py
Gold return (quarterly average LBMA price, WGC table) = real yield change + dollar change + 5 buyers' excess demand.
Excess demand = this quarter's tonnes minus the average of the previous 4 quarters (one rule for all buyers).
Explanatory only: same-quarter flows are circular. Outputs: outputs/stage2b/
"""
import os, itertools
from math import factorial
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW, OUT = "data/raw", "outputs/stage2b"; os.makedirs(OUT, exist_ok=True)
hac = lambda T: int(np.floor(4 * (T / 100) ** (2 / 9)))
R2START = pd.Period("2022Q1", freq="Q")          # regime 2 start, from Part A (break Dec 2021)

# ---------------- WGC Gold Balance, quarterly
g = pd.read_excel(f"{RAW}/manual_wgc_supply_demand.xlsx", sheet_name="Gold Balance", header=None)
qcols = [j for j in range(g.shape[1]) if isinstance(g.iloc[4, j], str) and g.iloc[4, j][:1] == "Q" and "'" in g.iloc[4, j]]
qidx = pd.PeriodIndex([f"20{g.iloc[4, j][-2:]}Q{g.iloc[4, j][1]}" for j in qcols], freq="Q")
def row(label):
    i = [k for k in range(g.shape[0]) if str(g.iloc[k, 1]).strip() == label][0]
    return pd.Series(g.iloc[i, qcols].astype(float).values, index=qidx)
wgc = pd.DataFrame({"price": row("LBMA Gold Price (US$/oz)"), "jewellery": row("Jewellery Consumption"),
                    "bar_coin": row("Total Bar and Coin"), "etf_total_wgc": row("ETFs and Similar Products"),
                    "cb": row("Central Bank and Other Institutions"), "recycling": row("Recycled Gold"),
                    "otc": row("OTC and other")})

# ---------------- regional ETF flows (monthly WGC holdings -> quarterly sums)
m = pd.read_csv("data/processed/gold_monthly.csv", index_col=0); m.index = pd.PeriodIndex(m.index, freq="M")
q = lambda s: s.groupby(s.index.asfreq("Q")).sum(min_count=3)
etf_west = q(m["S_etf_north_flow_t"] + m["S_etf_europe_flow_t"]); etf_asia = q(m["S_etf_asia_flow_t"])
etf_all = q(m["S_etf_total_flow_t"])

# ---------------- real yield and dollar: quarterly averages of daily FRED
def qavg(f, c):
    s = pd.read_csv(f"{RAW}/{f}", na_values=".", parse_dates=["date"]).set_index("date")[c].astype(float).dropna()
    return s.groupby(s.index.to_period("Q")).mean()
ry, usd = qavg("fred_DFII10.csv", "DFII10"), qavg("fred_DTWEXBGS.csv", "DTWEXBGS")

Q = pd.DataFrame(index=qidx)
Q["gold_ret"] = 100 * np.log(wgc.price).diff()
Q["real_yield"] = 100 * ry.diff().reindex(qidx)               # bp
Q["dollar"] = 100 * np.log(usd).diff().reindex(qidx)          # %
flows = pd.DataFrame({"etf_west": etf_west.reindex(qidx), "etf_asia": etf_asia.reindex(qidx),
                      "bar_coin": wgc.bar_coin, "cb": wgc.cb, "jewellery": wgc.jewellery})
for c in flows:
    Q[c] = (flows[c] - flows[c].shift(1).rolling(4, min_periods=4).mean()) / 100   # excess demand, per 100 t
Q = Q.join(flows.add_prefix("lvl_")).join(wgc[["recycling", "otc", "price"]])
Q.round(3).to_csv(f"{OUT}/quarterly_data.csv")

XS = ["real_yield", "dollar", "etf_west", "etf_asia", "bar_coin", "cb", "jewellery"]
LAB = {"real_yield": "Real yield", "dollar": "Dollar", "etf_west": "Western ETFs", "etf_asia": "Asian ETFs",
       "bar_coin": "Bar & coin", "cb": "Central banks", "jewellery": "Jewellery"}
UNIT = {"real_yield": "% per 1 bp", "dollar": "% per 1%"} | {c: "% per 100 t extra" for c in XS[2:]}
D = Q.dropna(subset=["gold_ret"] + XS)
print("sample:", D.index.min(), "-", D.index.max(), len(D), "quarters")


def fit(df, xs):
    return sm.OLS(df["gold_ret"], sm.add_constant(df[xs])).fit(cov_type="HAC", cov_kwds={"maxlags": hac(len(df))})


def shapley(df, xs):
    n = len(xs); r2 = {}
    for k in range(n + 1):
        for s in itertools.combinations(range(n), k):
            r2[s] = sm.OLS(df["gold_ret"], sm.add_constant(df[[xs[i] for i in s]])).fit().rsquared if s else 0.0
    sh = np.zeros(n)
    for s, v in r2.items():
        for j in range(n):
            if j not in s:
                sh[j] += factorial(len(s)) * factorial(n - len(s) - 1) / factorial(n) * (r2[tuple(sorted(s + (j,)))] - v)
    return dict(zip(xs, 100 * sh))


SAMPLES = {"Full 2011-26": D, "Regime 1: 2011-21": D[D.index < R2START], "Regime 2: 2022-26": D[D.index >= R2START]}
coef_rows, shap_rows, models = [], [], {}
for name, df in SAMPLES.items():
    mdl = fit(df, XS); models[name] = mdl
    sh = shapley(df, XS)
    for x in ["const"] + XS:
        coef_rows.append({"sample": name, "variable": "Constant (% per quarter)" if x == "const" else LAB[x],
                          "unit": "" if x == "const" else UNIT[x], "coef": round(mdl.params[x], 3), "hac_p": round(mdl.pvalues[x], 4)})
    shap_rows.append({"sample": name, "quarters": int(mdl.nobs), "R2": round(100 * mdl.rsquared, 1),
                      **{LAB[x]: round(sh[x], 1) for x in XS}})
C = pd.DataFrame(coef_rows); S = pd.DataFrame(shap_rows)
C.to_csv(f"{OUT}/coefficients.csv", index=False); S.to_csv(f"{OUT}/shapley_r2_share_pct.csv", index=False)

# Rates-only comparison (same quarters): how much do buyers add?
rates_only = {n: round(100 * sm.OLS(df["gold_ret"], sm.add_constant(df[["real_yield", "dollar"]])).fit().rsquared, 1) for n, df in SAMPLES.items()}

# ---------------- yearly contributions (% points), regime models (each regime explained by its own coefficients)
contrib = []
for name in ["Regime 1: 2011-21", "Regime 2: 2022-26"]:
    mdl, df = models[name], SAMPLES[name]
    for y, gq in df.groupby(df.index.year):
        r = {"year": y, "quarters": len(gq), "gold_actual": gq.gold_ret.sum()}
        for x in XS: r[LAB[x]] = mdl.params[x] * gq[x].sum()
        r["Constant (drift)"] = mdl.params["const"] * len(gq)
        r["Unexplained"] = r["gold_actual"] - sum(r[LAB[x]] for x in XS) - r["Constant (drift)"]
        contrib.append(r)
Y = pd.DataFrame(contrib).round(1); Y.to_csv(f"{OUT}/yearly_contributions_pp.csv", index=False)

# ---------------- out-of-sample (information only): estimate 2011-19, test 2020-26
tr, te = D[D.index < pd.Period("2020Q1", freq="Q")], D[D.index >= pd.Period("2020Q1", freq="Q")]
oos = {}
for nm, xs in {"Rates only": ["real_yield", "dollar"], "Rates + buyers": XS}.items():
    mm = sm.OLS(tr["gold_ret"], sm.add_constant(tr[xs])).fit()
    p = mm.params["const"] + te[xs] @ mm.params[xs]
    oos[nm] = round(1 - ((te.gold_ret - p) ** 2).sum() / ((te.gold_ret - tr.gold_ret.mean()) ** 2).sum(), 3)

# ---------------- checks and descriptive
check = {"etf_west+asia+other vs WGC quarterly ETF, corr": round(D.join(etf_all.rename("etf_all")).pipe(lambda x: x.etf_all.corr(x.lvl_etf_west + x.lvl_etf_asia + 0)), 3),
         "regional ETF total vs WGC quarterly ETF table, corr": round(pd.concat([etf_all.reindex(qidx), wgc.etf_total_wgc], axis=1).dropna().corr().iloc[0, 1], 3),
         "recycling vs gold return, corr (same quarter)": round(Q[["recycling", "gold_ret"]].dropna().corr().iloc[0, 1], 3)}
avg_tonnes = Q.groupby(Q.index < R2START)[[f"lvl_{c}" for c in flows]].mean().round(0)
avg_tonnes.index = ["Regime 2: 2022-26", "Regime 1: 2010-21"]; avg_tonnes.to_csv(f"{OUT}/average_tonnes_per_quarter.csv")

# ---------------- chart: yearly contributions by component, stacked bars, with actual gold return marked
cols = {"Rates & dollar": "#8a8984", "Western ETFs": "#2a78d6", "Asian ETFs": "#1baf7a", "Bar & coin": "#c9a227",
        "Central banks": "#eb6834", "Jewellery": "#8e5cd9", "Drift + unexplained": "#d9d7d0"}
P = Y.set_index("year")
P = pd.DataFrame({"Rates & dollar": P["Real yield"] + P["Dollar"], "Western ETFs": P["Western ETFs"], "Asian ETFs": P["Asian ETFs"],
                  "Bar & coin": P["Bar & coin"], "Central banks": P["Central banks"], "Jewellery": P["Jewellery"],
                  "Drift + unexplained": P["Constant (drift)"] + P["Unexplained"]})
fig, ax = plt.subplots(figsize=(11, 5.5), dpi=200)
pos, neg = np.zeros(len(P)), np.zeros(len(P))
for c in P:
    v = P[c].values
    ax.bar(P.index, np.where(v > 0, v, 0), bottom=pos, color=cols[c], width=0.7, edgecolor="white", lw=1, label=c)
    ax.bar(P.index, np.where(v < 0, v, 0), bottom=neg, color=cols[c], width=0.7, edgecolor="white", lw=1)
    pos += np.where(v > 0, v, 0); neg += np.where(v < 0, v, 0)
ax.scatter(Y.year, Y.gold_actual, color="#1f1f1e", zorder=5, s=28, label="Gold, actual")
ax.axhline(0, color="#999", lw=0.8); ax.axvline(2021.5, color="#1f1f1e", ls="--", lw=1)
ax.set_xticks(P.index); ax.set_ylabel("% points of gold's yearly return (sum of quarterly log returns)")
ax.set_title("What moved gold each year: rates, the dollar and each buyer group", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.text(0.01, -0.02, "Each regime uses its own coefficients (2011–21, 2022–26). Buyers measured as tonnes above their previous-4-quarter average. 2026 = Q1–Q3.", fontsize=8, color="#555")
fig.savefig(f"{OUT}/yearly_contributions.png", bbox_inches="tight", facecolor="white")

pd.set_option("display.width", 250)
print("\nR² rates only:", rates_only); print("\nShapley (% of variance explained, by variable):"); print(S.to_string(index=False))
print("\nCoefficients:"); print(C.pivot(index="variable", columns="sample", values="coef").to_string())
print(C.pivot(index="variable", columns="sample", values="hac_p").to_string())
print("\nOOS R², test 2020-26 (information only):", oos); print("\nChecks:", check)
print("\nAverage tonnes per quarter:"); print(avg_tonnes.to_string())
print("\nYearly contributions:"); print(Y.to_string(index=False))
pd.Series({**{f"R2_rates_only_{k}": v for k, v in rates_only.items()}, **{f"oos_{k}": v for k, v in oos.items()}, **check}).to_csv(f"{OUT}/summary.csv")
