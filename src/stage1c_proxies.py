"""
Stage 1c (Amendment 2, docs/preregistration.md section 13): do the exception-month proxies close the gap?
Run from project root:  python src/stage1c_proxies.py avg     (main design)
                        python src/stage1c_proxies.py end     (month-end design)
Models: 0 (pre-registered), A (Amendment 1 search), A2 (search incl. N8-N13), T (theory), B2 (A2 + circular).
Outputs: outputs/stage1c/<design>/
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
OUT = f"outputs/stage1c/{DESIGN}"; os.makedirs(OUT, exist_ok=True)
Y, ANCHOR = "gold_ret", "C1_real10"
LAB = {"C1_real10": "Real yield", "C2_bei10": "Breakeven", "C3_usd": "Dollar (broad)", "C4_fedfunds": "Fed funds",
       "C5_y2": "2y yield", "C6_cpi": "CPI", "C7_vix": "VIX", "C8_gepu": "Global EPU", "C9_gpr": "Geopolitical risk (% chg)",
       "C10_spx": "S&P 500", "C11_brent": "Brent", "C12_tpu": "Trade policy unc.",
       "N1_it_de_spread": "Italy-Germany spread", "N2_fed_assets": "Fed balance sheet", "N3_stress": "Financial stress",
       "N4_usd_em": "Dollar vs EM", "N5_cny": "Yuan", "N6a_de10": "German 10y", "N6b_jp10": "Japan 10y",
       "N7_momentum3": "Momentum (3m)",
       "N8_china_prem": "China premium", "N9_china_prem_chg": "China premium change", "N10_gpr_shock": "Geopolitical shock",
       "N11_fut_premium": "Futures-over-spot premium", "N12_termprem": "Term premium change", "N13_cb_tonnes": "Central bank buying (reported)",
       "X1_etf_west_flow_t": "ETF flows West (t)", "X2_etf_asia_flow_t": "ETF flows Asia (t)", "X3_cftc_change": "CFTC positioning change"}
OTHERS = [c for c in LAB if c[0] in "CN" and c != ANCHOR]          # 25 non-circular candidates
CIRC = ["X1_etf_west_flow_t", "X2_etf_asia_flow_t", "X3_cftc_change"]
THEORY = ["C1_real10", "C3_usd", "N8_china_prem", "N10_gpr_shock", "N11_fut_premium", "N12_termprem", "N13_cb_tonnes"]
MODEL_A = {"avg": ["C1_real10", "C3_usd", "C10_spx", "N6b_jp10"],       # from Amendment 1 (outputs/stage1b)
           "end": ["C1_real10", "C3_usd", "C7_vix", "N7_momentum3"]}[DESIGN]
MAXK = 3

d = pd.read_csv(FILE, index_col=0); d.index = pd.PeriodIndex(d.index, freq="M")
fit, val = d.loc["2010-01":"2014-12"], d.loc["2015-01":"2019-12"]
train, test = d.loc["2010-01":"2019-12"], d.loc["2020-01":"2026-10"]
hac = lambda T: int(np.floor(4 * (T / 100) ** (2 / 9)))
ex = pd.read_csv("outputs/exceptions/exception_months.csv")
robust_months = pd.PeriodIndex(ex.loc[ex.survives_monthend == "yes", "month"], freq="M")


def ols(df, xs, robust=True):
    df = df.dropna(subset=[Y] + xs)
    m = sm.OLS(df[Y], sm.add_constant(df[xs]))
    return m.fit(cov_type="HAC", cov_kwds={"maxlags": hac(len(df))}) if robust else m.fit()


def predict(m, df, xs):
    df = df.dropna(subset=[Y] + xs)
    return df[Y], m.params["const"] + df[xs] @ m.params[xs]


# ---------------- search (fit 2010-14, score on 2015-19)
res = []
for k in range(MAXK + 1):
    for extra in itertools.combinations(OTHERS, k):
        xs = [ANCHOR] + list(extra)
        m = ols(fit, xs, robust=False)
        yv, pv = predict(m, val, xs)
        r2v = 1 - ((yv - pv) ** 2).sum() / ((yv - fit[Y].mean()) ** 2).sum()
        res.append(dict(variables=" + ".join(LAB[x] for x in xs), k=len(xs), fit_r2=round(m.rsquared, 3),
                        val_oos_r2=round(r2v, 4), val_n=len(yv), cols=xs))
res = pd.DataFrame(res).sort_values("val_oos_r2", ascending=False)
res.drop(columns="cols").to_csv(f"{OUT}/search_all_models.csv", index=False)
A2 = res.iloc[0]["cols"]

MODELS = {"Model 0 (real yield)": [ANCHOR], "Model A (Amendment 1)": MODEL_A, "Model A2 (search incl. proxies)": A2,
          "Model T (theory: one proxy per cause)": THEORY, "Model B2 (A2 + circular)": A2 + CIRC}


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


rows, contrib, fitted, shap, coefs = [], [], {}, {}, {}
for name, xs in MODELS.items():
    m = ols(train, xs)
    bench = train.dropna(subset=[Y] + xs)[Y].mean()
    yt, pt = predict(m, test, xs)
    ya, pa = predict(m, d.loc["2010-01":"2026-10"], xs)
    gap = ya - pa
    exm = [p for p in robust_months if p in gap.index]
    fitted[name] = pt
    gaps_yr = gap.groupby(gap.index.year).sum()
    rows.append(dict(model=name, variables=", ".join(LAB[c] for c in xs), train_n=int(m.nobs), train_r2=round(m.rsquared, 3),
                     test_n=len(yt), test_oos_r2=round(1 - ((yt - pt) ** 2).sum() / ((yt - bench) ** 2).sum(), 3),
                     exception_gap_sq=round(float((gap.loc[exm] ** 2).sum()), 1), exception_months_used=len(exm),
                     **{f"unexplained_{y}": round(float(gaps_yr.get(y, np.nan)), 1) for y in [2022, 2023, 2024, 2025]}))
    coefs[name] = pd.DataFrame({"variable": ["const"] + [LAB[c] for c in xs], "coef": m.params.round(4).values,
                                "hac_p": m.pvalues.round(4).values})
    shap[name] = shapley(train, xs)
    for y, g in d.loc["2010":"2026-10"].dropna(subset=[Y] + xs).groupby(lambda p: p.year):
        r = {"model": name, "year": y, "gold_actual": round(g[Y].sum(), 1)}
        for c in xs:
            r[LAB[c]] = round(m.params[c] * g[c].sum(), 1)
        r["constant"] = round(m.params["const"] * len(g), 1)
        r["unexplained"] = round(r["gold_actual"] - sum(r[LAB[c]] for c in xs) - r["constant"], 1)
        contrib.append(r)

summ = pd.DataFrame(rows)
base = summ.loc[summ.model.str.startswith("Model A ("), "exception_gap_sq"].iloc[0]
summ["exception_gap_closed_vs_A_pct"] = (100 * (1 - summ.exception_gap_sq / base)).round(1)
summ.to_csv(f"{OUT}/models_summary.csv", index=False)
pd.DataFrame(contrib).to_csv(f"{OUT}/yearly_contributions.csv", index=False)
pd.concat([c.assign(model=k) for k, c in coefs.items()]).to_csv(f"{OUT}/coefficients.csv", index=False)
json.dump({"design": DESIGN, "models_tried": len(res), "model_A2": [LAB[c] for c in A2],
           "top10": res.head(10)[["variables", "val_oos_r2"]].to_dict("records"), "shapley_train_pct": shap},
          open(f"{OUT}/summary.json", "w"), indent=2)

# ---------------- chart: unexplained points per year, 2010-2026, by model
fig, ax = plt.subplots(figsize=(11, 5), dpi=200)
cc = pd.DataFrame(contrib)
for (name, col) in zip(MODELS, ["#b5b3ab", "#eb6834", "#2a78d6", "#8e5cd9", "#1baf7a"]):
    s = cc[cc.model == name].set_index("year")["unexplained"]
    ax.plot(s.index, s.values, marker="o", ms=4, lw=1.8, color=col, label=name)
ax.axhline(0, color="#d0cfc9", lw=0.8); ax.axvline(2019.5, color="#1f1f1e", ls="--", lw=1)
ax.text(2014.5, ax.get_ylim()[1] * 0.9, "Train", ha="center", fontsize=9); ax.text(2023, ax.get_ylim()[1] * 0.9, "Test", ha="center", fontsize=9)
ax.set_ylabel("unexplained gold return, % points per year")
ax.set_title(f"How much of gold's yearly move each model leaves unexplained ({'monthly average' if DESIGN == 'avg' else 'month-end'} design)",
             loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=8, loc="upper left")
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.savefig(f"{OUT}/unexplained_by_year.png", bbox_inches="tight", facecolor="white")

pd.set_option("display.width", 250)
print("models tried:", len(res), "| A2:", [LAB[c] for c in A2])
print(summ.drop(columns=["variables"]).to_string(index=False))
print("\nTop 10 validation:"); print(res.head(10)[["variables", "val_oos_r2"]].to_string(index=False))
for k in ["Model T (theory: one proxy per cause)", "Model B2 (A2 + circular)"]:
    print("\n", k); print(coefs[k].to_string(index=False)); print("Shapley %:", shap[k])
