"""
Stage 1: baseline model, variable selection and out-of-sample test (H1).
Run from project root:  python src/stage1_selection.py
Follows docs/preregistration.md sections 4-6. Outputs go to outputs/stage1/.
"""
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
from statsmodels.stats.stattools import jarque_bera
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.linear_model import Lasso
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "outputs/stage1"
import os; os.makedirs(OUT, exist_ok=True)
LAB = {"C1_real10": "C1 Real yield", "C2_bei10": "C2 Breakeven", "C3_usd": "C3 Dollar", "C4_fedfunds": "C4 Fed funds",
       "C5_y2": "C5 2y yield", "C6_cpi": "C6 CPI", "C7_vix": "C7 VIX", "C8_gepu": "C8 Global EPU",
       "C9_gpr": "C9 Geopolitical risk", "C10_spx": "C10 S&P 500", "C11_brent": "C11 Brent", "C12_tpu": "C12 Trade policy unc."}
EXPECT = {"C1_real10": "-", "C2_bei10": "+", "C3_usd": "-", "C4_fedfunds": "-", "C5_y2": "-", "C6_cpi": "+", "C7_vix": "+",
          "C8_gepu": "+", "C9_gpr": "+", "C10_spx": "- or 0", "C11_brent": "+", "C12_tpu": "+"}
CAND = list(LAB)
Y = "gold_ret"

d = pd.read_csv("data/processed/gold_monthly.csv", index_col=0)
d.index = pd.PeriodIndex(d.index, freq="M")
train = d.loc["2010-01":"2019-12"].dropna(subset=[Y] + CAND)
test_all = d.loc["2020-01":"2026-10"]
hac_lags = lambda T: int(np.floor(4 * (T / 100) ** (2 / 9)))
log = {}


def ols(df, xs):
    X = sm.add_constant(df[xs])
    return sm.OLS(df[Y], X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags(len(df))})


# ---------------- 1. full model on training sample
full = ols(train, CAND)
log["train_n"] = len(train); log["hac_lags_train"] = hac_lags(len(train))
log["full_model_r2"] = round(full.rsquared, 3); log["full_model_adj_r2"] = round(full.rsquared_adj, 3)

# ---------------- 2. general-to-specific
keep, path = CAND.copy(), []
while True:
    m = ols(train, keep)
    p = m.pvalues.drop("const")
    worst = p.idxmax()
    if p[worst] < 0.05:
        break
    path.append(dict(step=len(path) + 1, dropped=LAB[worst], p_value=round(p[worst], 3),
                     remaining=len(keep) - 1, adj_r2_before=round(m.rsquared_adj, 3)))
    keep.remove(worst)
gts = keep
pd.DataFrame(path).to_csv(f"{OUT}/gts_path.csv", index=False)

# ---------------- 3. LASSO with expanding-window CV, 1-SE rule
sc = StandardScaler().fit(train[CAND])
Xs = sc.transform(train[CAND]); y = train[Y].values
alphas = np.logspace(np.log10(3), np.log10(0.005), 120)
tss = TimeSeriesSplit(n_splits=5)
mse = np.zeros((len(alphas), 5))
for k, (tr, va) in enumerate(tss.split(Xs)):
    s2 = StandardScaler().fit(train[CAND].values[tr])          # scale inside each fold: no look-ahead
    xtr, xva = s2.transform(train[CAND].values[tr]), s2.transform(train[CAND].values[va])
    for i, a in enumerate(alphas):
        mdl = Lasso(alpha=a, max_iter=50000).fit(xtr, y[tr])
        mse[i, k] = np.mean((y[va] - mdl.predict(xva)) ** 2)
mean_mse, se_mse = mse.mean(1), mse.std(1, ddof=1) / np.sqrt(5)
i_min = int(mean_mse.argmin())
i_1se = int(np.where(mean_mse <= mean_mse[i_min] + se_mse[i_min])[0].min())   # largest alpha within 1 SE (alphas descending)
a_1se, a_min = alphas[i_1se], alphas[i_min]
lasso = Lasso(alpha=a_1se, max_iter=50000).fit(Xs, y)
lasso_min = Lasso(alpha=a_min, max_iter=50000).fit(Xs, y)
lasso_sel = [c for c, b in zip(CAND, lasso.coef_) if abs(b) > 1e-8]
coef_path = np.array([Lasso(alpha=a, max_iter=50000).fit(Xs, y).coef_ for a in alphas])
log.update(lasso_alpha_1se=round(a_1se, 4), lasso_alpha_min=round(a_min, 4),
           lasso_selected=[LAB[c] for c in lasso_sel], gts_selected=[LAB[c] for c in gts])

# ---------------- 4. final model
final = [c for c in CAND if c in gts and c in lasso_sel]
log["final_rule"] = "intersection"
if not final:
    final, log["final_rule"] = gts, "intersection empty -> general-to-specific set"
log["final"] = [LAB[c] for c in final]
fm = ols(train, final)

# candidate table
rows = []
for c in CAND:
    rows.append(dict(variable=LAB[c], expected=EXPECT[c], coef_full=round(full.params[c], 4),
                     p_full=round(full.pvalues[c], 3),
                     sign_matches=("yes" if (EXPECT[c].startswith("+") and full.params[c] > 0) or
                                   (EXPECT[c].startswith("-") and full.params[c] < 0) else "no"),
                     gts="kept" if c in gts else "dropped",
                     lasso_1se_std_coef=round(lasso.coef_[CAND.index(c)], 4),
                     lasso_min_std_coef=round(lasso_min.coef_[CAND.index(c)], 4),
                     final="KEPT" if c in final else "dropped",
                     reason=("selected by both methods" if c in final else
                             "dropped by G-to-S and LASSO" if (c not in gts and c not in lasso_sel) else
                             "dropped by G-to-S only" if c not in gts else "dropped by LASSO only")))
pd.DataFrame(rows).to_csv(f"{OUT}/candidates.csv", index=False)

# final model table and diagnostics
ft = pd.DataFrame({"coef": fm.params.round(4), "hac_se": fm.bse.round(4), "t": fm.tvalues.round(2), "p": fm.pvalues.round(4)})
ft.index = ["const"] + [LAB[c] for c in final]
ft.to_csv(f"{OUT}/final_model_train.csv")
ols_plain = sm.OLS(train[Y], sm.add_constant(train[final])).fit()
lb = acorr_ljungbox(ols_plain.resid, lags=[6, 12], return_df=True)
bp = het_breuschpagan(ols_plain.resid, ols_plain.model.exog)
jb = jarque_bera(ols_plain.resid)
Xf = sm.add_constant(train[final]).values
vifs = {LAB[c]: round(variance_inflation_factor(Xf, i + 1), 2) for i, c in enumerate(final)} if len(final) > 1 else {}
log["final_train"] = dict(n=int(fm.nobs), r2=round(fm.rsquared, 3), adj_r2=round(fm.rsquared_adj, 3),
                          ljung_box_p_lag6=round(lb.lb_pvalue.iloc[0], 3), ljung_box_p_lag12=round(lb.lb_pvalue.iloc[1], 3),
                          breusch_pagan_p=round(bp[1], 3), jarque_bera_p=round(float(jb[1]), 3), vif=vifs)

# ---------------- 5. out-of-sample
test = test_all.dropna(subset=[Y] + final)
bench = train[Y].mean()
pred_fixed = fm.params["const"] + test[final] @ fm.params[final]
sse_m = ((test[Y] - pred_fixed) ** 2).sum(); sse_b = ((test[Y] - bench) ** 2).sum()
# expanding window: re-fit on all data up to t-1 (from 2010), predict t with actual factors
allv = d.loc["2010-01":"2026-10"].dropna(subset=[Y] + final)
pe, be = [], []
for t in test.index:
    past = allv.loc[:t - 1]
    mm = sm.OLS(past[Y], sm.add_constant(past[final])).fit()
    pe.append(mm.params["const"] + (allv.loc[t, final] * mm.params[final]).sum())
    be.append(past[Y].mean())
pe, be = pd.Series(pe, index=test.index), pd.Series(be, index=test.index)
sse_me, sse_be = ((test[Y] - pe) ** 2).sum(), ((test[Y] - be) ** 2).sum()
log["oos"] = dict(test_start=str(test.index.min()), test_end=str(test.index.max()), test_n=len(test),
                  fixed_oos_r2=round(1 - sse_m / sse_b, 3),
                  fixed_rmse_model=round(np.sqrt(sse_m / len(test)), 3), fixed_rmse_bench=round(np.sqrt(sse_b / len(test)), 3),
                  expanding_oos_r2=round(1 - sse_me / sse_be, 3),
                  expanding_rmse_model=round(np.sqrt(sse_me / len(test)), 3), expanding_rmse_bench=round(np.sqrt(sse_be / len(test)), 3))
log["H1_supported"] = bool(log["oos"]["fixed_oos_r2"] > 0 and log["oos"]["fixed_rmse_model"] < log["oos"]["fixed_rmse_bench"])
# by-year OOS fit (fixed coefficients)
yr = pd.DataFrame({"actual": test[Y], "fitted": pred_fixed})
yr["year"] = yr.index.year
by_year = yr.groupby("year").apply(lambda g: pd.Series({
    "months": len(g), "actual_sum_pct": round(g.actual.sum(), 1), "fitted_sum_pct": round(g.fitted.sum(), 1),
    "oos_r2": round(1 - ((g.actual - g.fitted) ** 2).sum() / ((g.actual - bench) ** 2).sum(), 3)}))
by_year.to_csv(f"{OUT}/oos_by_year.csv")

# ---------------- 6. full-sample reference
fs = ols(allv, final)
fst = pd.DataFrame({"coef": fs.params.round(4), "hac_se": fs.bse.round(4), "p": fs.pvalues.round(4)})
fst.index = ["const"] + [LAB[c] for c in final]
fst.to_csv(f"{OUT}/final_model_fullsample.csv")
log["full_sample"] = dict(n=int(fs.nobs), r2=round(fs.rsquared, 3))

# ---------------- charts
C = ["#2a78d6", "#eb6834", "#1baf7a", "#8e5cd9", "#d4a017", "#c2410c", "#0e9fb3", "#6b6a64", "#d6336c", "#3d5a80", "#7a9e1f", "#9c6644"]
fig, ax = plt.subplots(figsize=(10, 5.5), dpi=200)
for j, c in enumerate(CAND):
    ax.plot(np.log10(alphas), coef_path[:, j], color=C[j], lw=1.8 if c in final else 1.1,
            alpha=1 if c in lasso_sel else 0.45, label=LAB[c])
ax.axvline(np.log10(a_1se), color="#1f1f1e", ls="--", lw=1); ax.text(np.log10(a_1se), ax.get_ylim()[1] * 0.92, " 1-SE penalty", fontsize=8)
ax.axhline(0, color="#d0cfc9", lw=0.8)
ax.invert_xaxis(); ax.set_xlabel("log10 penalty (left = strong, right = weak)"); ax.set_ylabel("standardised coefficient")
ax.set_title("LASSO path, training sample 2010–2019: which variables survive as the penalty weakens", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="lower left")
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.savefig(f"{OUT}/lasso_path.png", bbox_inches="tight", facecolor="white")

fit_all = fm.params["const"] + allv[final] @ fm.params[final]
fig, ax = plt.subplots(figsize=(11, 5), dpi=200)
ax.plot(allv.index.to_timestamp(), allv[Y], color="#6b6a64", lw=1.2, label="Actual monthly gold return (%)")
ax.plot(allv.index.to_timestamp(), fit_all, color="#2a78d6", lw=1.6, label="Fitted: 2010–19 coefficients, actual factor moves")
ax.axvline(pd.Timestamp("2020-01-01"), color="#1f1f1e", ls="--", lw=1)
ax.text(pd.Timestamp("2014-06-01"), ax.get_ylim()[1] * 0.92, "Train", ha="center", fontsize=9)
ax.text(pd.Timestamp("2023-06-01"), ax.get_ylim()[1] * 0.92, "Test (not used for selection)", ha="center", fontsize=9)
ax.axhline(0, color="#d0cfc9", lw=0.8)
ax.set_title(f"Final model vs actual gold returns. Test-period R² = {log['oos']['fixed_oos_r2']:.2f}", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=8.5, loc="lower left")
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.savefig(f"{OUT}/actual_vs_fitted.png", bbox_inches="tight", facecolor="white")

json.dump(log, open(f"{OUT}/stage1_log.json", "w"), indent=2)
print(json.dumps(log, indent=2))
print("\nCandidates:\n", pd.DataFrame(rows).drop(columns=["lasso_min_std_coef"]).to_string(index=False))
print("\nG-to-S path:\n", pd.DataFrame(path).to_string(index=False))
print("\nFinal model (train, HAC):\n", ft.to_string())
print("\nFull-sample reference:\n", fst.to_string())
print("\nOOS by year:\n", by_year.to_string())
