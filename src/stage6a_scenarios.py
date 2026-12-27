"""
Stage 6A (Amendment 5, docs/preregistration.md section 16): scenario tool and H7.
Run from project root:  python src/stage6a_scenarios.py
Month-end design. gold return = a + b * real-yield change (bp) + c * dollar change (%), per regime (2010-21, 2022-26).
Scenario outputs: expected move, 10th-90th percentile range, chance of a rise (from the regime's empirical residuals).
H7: model fitted on 2010-19 only, applied to the factor moves that actually happened in 2020-26; Brier skill vs base rate.
Outputs: outputs/stage6a/
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

OUT = "outputs/stage6a"; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(6)
e = pd.read_csv("data/processed/gold_monthend.csv", index_col=0); e.index = pd.PeriodIndex(e.index, freq="M")
RY = [-50, -25, 0, 25, 50]; USD = [-3, -1.5, 0, 1.5, 3]


def frame(h):
    d = pd.DataFrame({"gold": e.gold_ret.rolling(h).sum(),
                      "ry": 100 * e.lvl_C1_real10.diff(h),
                      "usd": 100 * np.log(e.lvl_C3_usd).diff(h)}).dropna()
    return d[d.index >= pd.Period("2010-01", freq="M") + (h - 1)]


def fit(d, h):
    return sm.OLS(d.gold, sm.add_constant(d[["ry", "usd"]])).fit(cov_type="HAC", cov_kwds={"maxlags": max(h, 2)})


def odds(fitted, resid):                       # chance of a rise and 10/90 range, from empirical residuals
    r = np.asarray(resid)
    return (r[None, :] > -np.asarray(fitted)[:, None]).mean(1)


REG = {"2010-21": ("2010-01", "2021-12"), "2022-26": ("2022-01", "2026-10")}
grid_rows, coef_rows, models = [], [], {}
for h in (1, 3):
    d = frame(h)
    for reg, (a, b) in REG.items():
        s = d.loc[a:b]; m = fit(s, h); models[(h, reg)] = (m, s)
        coef_rows.append({"horizon_m": h, "regime": reg, "months": int(m.nobs), "const": m.params.const,
                          "per_+25bp_real_yield": 25 * m.params.ry, "p_ry": m.pvalues.ry,
                          "per_+1.5pct_dollar": 1.5 * m.params.usd, "p_usd": m.pvalues.usd, "R2": m.rsquared,
                          "base_up_rate": (s.gold > 0).mean()})
        res = m.resid.values
        for ry in RY:
            for u in USD:
                f = m.params.const + m.params.ry * ry + m.params.usd * u
                grid_rows.append({"horizon_m": h, "regime": reg, "real_yield_bp": ry, "dollar_pct": u,
                                  "expected_gold_pct": round(f, 2), "p10_pct": round(f + np.percentile(res, 10), 2),
                                  "p90_pct": round(f + np.percentile(res, 90), 2), "chance_up": round(float(odds([f], res)[0]), 2)})
G = pd.DataFrame(grid_rows); G.to_csv(f"{OUT}/scenario_grid.csv", index=False)
C = pd.DataFrame(coef_rows).round(3); C.to_csv(f"{OUT}/scenario_coefficients.csv", index=False)

# ---------------- H7: fit 2010-19, test 2020-26 on actual factor moves
brier = lambda y, p: float(np.mean((y - p) ** 2))
h7 = []
for h in (1, 3):
    d = frame(h)
    tr, te = d.loc[:"2019-12"], d.loc["2020-01":]
    m = sm.OLS(tr.gold, sm.add_constant(tr[["ry", "usd"]])).fit()
    f_te = m.predict(sm.add_constant(te[["ry", "usd"]]))
    p = odds(f_te.values, m.resid.values); y = (te.gold > 0).astype(float).values; base = (tr.gold > 0).mean()
    bss = 1 - brier(y, p) / brier(y, np.full(len(y), base))
    n = len(y); st = np.arange(n - 5); boots = []
    for _ in range(5000):
        idx = np.concatenate([np.arange(s, s + 6) for s in rng.choice(st, int(np.ceil(n / 6)))])[:n]
        boots.append(1 - brier(y[idx], p[idx]) / brier(y[idx], np.full(n, base)))
    sub = te.index >= pd.Period("2022-01", freq="M")
    nov = slice(0, None, h)
    h7.append({"horizon_m": h, "test_months": n, "base_rate_train": round(base, 3), "up_rate_test": round(y.mean(), 3),
               "BSS": round(bss, 3), "ci90_low": round(np.percentile(boots, 5), 3), "ci90_high": round(np.percentile(boots, 95), 3),
               "AUC": round(roc_auc_score(y, p), 3),
               "hit_rate_when_p>0.5": round(float(y[p > 0.5].mean()), 3), "months_p>0.5": int((p > 0.5).sum()),
               "hit_rate_when_p<0.5 (gold fell)": round(float(1 - y[p < 0.5].mean()), 3), "months_p<0.5": int((p < 0.5).sum()),
               "BSS_2022_26": round(1 - brier(y[sub], p[sub]) / brier(y[sub], np.full(sub.sum(), base)), 3),
               "BSS_nonoverlap": round(1 - brier(y[nov], p[nov]) / brier(y[nov], np.full(len(y[nov]), base)), 3),
               "oos_R2_expected_move": round(1 - ((te.gold - f_te) ** 2).sum() / ((te.gold - tr.gold.mean()) ** 2).sum(), 3),
               "avg_actual_minus_expected_pct": round(float((te.gold - f_te).mean()), 2)})
H7 = pd.DataFrame(h7); H7.to_csv(f"{OUT}/h7_test.csv", index=False)
H7_ok = bool((H7.iloc[0].BSS > 0) and (H7.iloc[0].ci90_low > 0))

# ---------------- chart: chance gold rises in 1 month, by scenario, old vs new rules
cmap = LinearSegmentedColormap.from_list("div", ["#d1573a", "#f4f3ef", "#2a78d6"])
fig, axs = plt.subplots(1, 2, figsize=(12, 5.2), dpi=200)
for ax, reg in zip(axs, REG):
    g = G[(G.horizon_m == 1) & (G.regime == reg)].pivot(index="real_yield_bp", columns="dollar_pct", values="chance_up").loc[RY[::-1]]
    ex = G[(G.horizon_m == 1) & (G.regime == reg)].pivot(index="real_yield_bp", columns="dollar_pct", values="expected_gold_pct").loc[RY[::-1]]
    ax.imshow(g.values, cmap=cmap, norm=TwoSlopeNorm(0.5, 0, 1), aspect="auto")
    for i in range(len(RY)):
        for j in range(len(USD)):
            ax.text(j, i, f"{g.values[i, j]:.0%}\n{ex.values[i, j]:+.1f}%", ha="center", va="center", fontsize=8.5, color="#1f1f1e")
    ax.set_xticks(range(len(USD))); ax.set_xticklabels([f"{u:+g}%" for u in USD])
    ax.set_yticks(range(len(RY))); ax.set_yticklabels([f"{r:+d} bp" for r in RY[::-1]])
    ax.set_xlabel("dollar change over the month"); ax.set_ylabel("real yield change over the month")
    ax.set_title(f"Rules of {reg}", loc="left", fontsize=10, fontweight="bold")
fig.suptitle("If real yields and the dollar move like this in a month, chance gold rises (first number) and expected move (second)",
             x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.text(0.01, -0.01, "Month-end GLD returns. Odds from each regime's own residuals. 2022–26 rules are indicative (58 months, not testable out-of-sample).",
         fontsize=8, color="#555")
fig.tight_layout(); fig.savefig(f"{OUT}/scenario_heatmaps.png", bbox_inches="tight", facecolor="white")

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(C.to_string(index=False)); print("\nH7:"); print(H7.T.to_string()); print("\nH7 supported:", H7_ok)
print(G[(G.horizon_m == 1) & (G.dollar_pct.isin([-1.5, 0, 1.5])) & (G.real_yield_bp.isin([-25, 0, 25]))].to_string(index=False))
pd.Series({"H7_supported": H7_ok}).to_csv(f"{OUT}/h7_result.csv")
