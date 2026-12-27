"""
Stage 1b (Amendment 1, docs/preregistration.md section 12): split-training search, Models 0 / A / B.
Run from project root:  python src/stage1b_search.py avg     (main design)
                        python src/stage1b_search.py end     (month-end design)
Outputs: outputs/stage1b/<design>/
"""
import sys, os, json, itertools
from math import factorial
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DESIGN = sys.argv[1] if len(sys.argv) > 1 else "avg"
FILE = {"avg": "data/processed/gold_monthly.csv", "end": "data/processed/gold_monthend.csv"}[DESIGN]
OUT = f"outputs/stage1b/{DESIGN}"; os.makedirs(OUT, exist_ok=True)
Y, ANCHOR = "gold_ret", "C1_real10"
LAB = {"C1_real10": "Real yield", "C2_bei10": "Breakeven", "C3_usd": "Dollar (broad)", "C4_fedfunds": "Fed funds",
       "C5_y2": "2y yield", "C6_cpi": "CPI", "C7_vix": "VIX", "C8_gepu": "Global EPU", "C9_gpr": "Geopolitical risk",
       "C10_spx": "S&P 500", "C11_brent": "Brent", "C12_tpu": "Trade policy unc.",
       "N1_it_de_spread": "Italy-Germany spread", "N2_fed_assets": "Fed balance sheet", "N3_stress": "Financial stress",
       "N4_usd_em": "Dollar vs EM", "N5_cny": "Yuan", "N6a_de10": "German 10y", "N6b_jp10": "Japan 10y",
       "N7_momentum3": "Momentum (3m)", "X1_etf_west_flow_t": "ETF flows West (t)", "X2_etf_asia_flow_t": "ETF flows Asia (t)",
       "X3_cftc_change": "CFTC positioning change"}
OTHERS = [c for c in LAB if c[0] in "CN" and c != ANCHOR]          # 19 non-circular candidates
CIRC = ["X1_etf_west_flow_t", "X2_etf_asia_flow_t", "X3_cftc_change"]
MAXK = 3

d = pd.read_csv(FILE, index_col=0); d.index = pd.PeriodIndex(d.index, freq="M")
fit, val = d.loc["2010-01":"2014-12"], d.loc["2015-01":"2019-12"]
train, test = d.loc["2010-01":"2019-12"], d.loc["2020-01":"2026-10"]
hac = lambda T: int(np.floor(4 * (T / 100) ** (2 / 9)))


def ols(df, xs, robust=True):
    df = df.dropna(subset=[Y] + xs)
    m = sm.OLS(df[Y], sm.add_constant(df[xs]))
    return m.fit(cov_type="HAC", cov_kwds={"maxlags": hac(len(df))}) if robust else m.fit()


def oos_r2(model, df, xs, bench):
    df = df.dropna(subset=[Y] + xs)
    pred = model.params["const"] + df[xs] @ model.params[xs]
    return 1 - ((df[Y] - pred) ** 2).sum() / ((df[Y] - bench) ** 2).sum(), len(df), pred


# ---------------- search (fit 2010-14, score on 2015-19)
res = []
for k in range(MAXK + 1):
    for extra in itertools.combinations(OTHERS, k):
        xs = [ANCHOR] + list(extra)
        m = ols(fit, xs, robust=False)
        r2v, nv, _ = oos_r2(m, val, xs, fit[Y].mean())
        res.append(dict(variables=" + ".join(LAB[x] for x in xs), k=len(xs), fit_r2=round(m.rsquared, 3),
                        val_oos_r2=round(r2v, 4), val_n=nv, cols=xs))
res = pd.DataFrame(res).sort_values("val_oos_r2", ascending=False)
res.drop(columns="cols").to_csv(f"{OUT}/search_all_models.csv", index=False)
A = res.iloc[0]["cols"]
summary = {"design": DESIGN, "models_tried": len(res), "model_A": [LAB[c] for c in A],
           "model_A_val_oos_r2": res.iloc[0]["val_oos_r2"],
           "anchor_only_val_oos_r2": float(res.loc[res.k == 1, "val_oos_r2"].iloc[0]),
           "top10": res.head(10)[["variables", "val_oos_r2"]].to_dict("records")}

# ---------------- evaluate Models 0, A, B: estimate 2010-19, test 2020-Oct 2026 once
MODELS = {"Model 0 (pre-registered)": [ANCHOR], "Model A (search)": A, "Model B (A + circular)": A + CIRC}


def shapley(df, xs):
    df = df.dropna(subset=[Y] + xs); n = len(xs); r2 = {}
    for k in range(n + 1):
        for s in itertools.combinations(range(n), k):
            r2[s] = sm.OLS(df[Y], sm.add_constant(df[[xs[i] for i in s]])).fit().rsquared if s else 0.0
    sh = np.zeros(n)
    for s, v in r2.items():
        for j in range(n):
            if j not in s:
                w = factorial(len(s)) * factorial(n - len(s) - 1) / factorial(n)
                sh[j] += w * (r2[tuple(sorted(s + (j,)))] - v)
    return {LAB[x]: round(100 * v, 1) for x, v in zip(xs, sh)}


rows, contrib_all, fitted = [], [], {}
for name, xs in MODELS.items():
    m = ols(train, xs)
    r2t, nt, pred = oos_r2(m, test, xs, train.dropna(subset=[Y] + xs)[Y].mean())
    tt = test.dropna(subset=[Y] + xs)
    fitted[name] = pred
    rows.append(dict(model=name, variables=", ".join(LAB[c] for c in xs), train_n=int(m.nobs), train_r2=round(m.rsquared, 3),
                     train_adj_r2=round(m.rsquared_adj, 3), test_n=nt, test_start=str(tt.index.min()), test_end=str(tt.index.max()),
                     test_oos_r2=round(r2t, 3)))
    coefs = pd.DataFrame({"coef": m.params.round(4), "hac_p": m.pvalues.round(4)})
    coefs.index = ["const"] + [LAB[c] for c in xs]
    coefs.to_csv(f"{OUT}/coefs_{name.split()[1]}.csv")
    summary[f"shapley_{name.split()[1]}"] = shapley(train, xs)
    # yearly contributions (percentage points), train and test
    for y, g in d.loc["2010":"2026-10"].dropna(subset=[Y] + xs).groupby(lambda p: p.year):
        r = {"model": name, "year": y, "gold_actual": round(g[Y].sum(), 1)}
        for c in xs:
            r[LAB[c]] = round(m.params[c] * g[c].sum(), 1)
        r["constant"] = round(m.params["const"] * len(g), 1)
        r["unexplained"] = round(r["gold_actual"] - sum(r[LAB[c]] for c in xs) - r["constant"], 1)
        contrib_all.append(r)
pd.DataFrame(rows).to_csv(f"{OUT}/models_summary.csv", index=False)
pd.DataFrame(contrib_all).to_csv(f"{OUT}/yearly_contributions.csv", index=False)
summary["models"] = rows
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=2, default=str)

# ---------------- chart: test period actual vs fitted
fig, ax = plt.subplots(figsize=(11, 5), dpi=200)
tt = test.dropna(subset=[Y])
ax.plot(tt.index.to_timestamp(), tt[Y], color="#6b6a64", lw=1.3, label="Actual")
for (name, p), col in zip(fitted.items(), ["#eb6834", "#2a78d6", "#1baf7a"]):
    r2 = [r["test_oos_r2"] for r in rows if r["model"] == name][0]
    ax.plot(p.index.to_timestamp(), p, color=col, lw=1.6, label=f"{name}: test R² {r2:.2f}")
ax.axhline(0, color="#d0cfc9", lw=0.8)
ax.set_title(f"Test period 2020–2026: actual vs fitted monthly gold return ({'monthly average' if DESIGN == 'avg' else 'month-end'} design)",
             loc="left", fontsize=11, fontweight="bold")
ax.set_ylabel("% per month"); ax.legend(frameon=False, fontsize=8.5, loc="lower left")
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.savefig(f"{OUT}/test_actual_vs_fitted.png", bbox_inches="tight", facecolor="white")

print(json.dumps({k: v for k, v in summary.items() if k != "top10"}, indent=2, default=str))
print("\nTop 10 on validation:"); print(res.head(10)[["variables", "fit_r2", "val_oos_r2", "val_n"]].to_string(index=False))
