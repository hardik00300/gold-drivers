"""
Stage 2 Part A (Amendment 3, docs/preregistration.md section 14): when did the relationships change?
Run from project root:  python src/stage2a_breaks.py
Needs R with the strucchange package (src/stage2a_breaks.R does the Bai-Perron, sup-F, Chow and CUSUM tests).
Models: Model 0 (real yield) and Model A (Amendment 1), both designs. Full sample 2010-01 to 2026-10.
Outputs: outputs/stage2a/
"""
import os, subprocess
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "outputs/stage2a"; os.makedirs(OUT, exist_ok=True)
Y = "gold_ret"
FILES = {"avg": "data/processed/gold_monthly.csv", "end": "data/processed/gold_monthend.csv"}
MODELS = {("avg", "model0"): ["C1_real10"], ("avg", "modelA"): ["C1_real10", "C3_usd", "C10_spx", "N6b_jp10"],
          ("end", "model0"): ["C1_real10"], ("end", "modelA"): ["C1_real10", "C3_usd", "C7_vix", "N7_momentum3"]}
LAB = {"C1_real10": "Real yield", "C3_usd": "Dollar", "C10_spx": "S&P 500", "N6b_jp10": "Japan 10y",
       "C7_vix": "VIX", "N7_momentum3": "Momentum (3m)"}
WIN = 36

tests, roll = [], {}
for (design, mname), xs in MODELS.items():
    d = pd.read_csv(FILES[design], index_col=0).loc["2010-01":"2026-10", [Y] + xs].dropna()
    lab = f"{design}_{mname}"
    inp = f"{OUT}/_input_{lab}.csv"
    d.rename(columns={Y: "y"}).rename_axis("month").reset_index().to_csv(inp, index=False)
    r = subprocess.run(["Rscript", "src/stage2a_breaks.R", inp, OUT, lab], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(r.stderr)
    os.remove(inp)
    tests.append(pd.read_csv(f"{OUT}/tests_{lab}.csv")); os.remove(f"{OUT}/tests_{lab}.csv")
    # rolling 36-month coefficients with 95% HAC bands
    rows = []
    for i in range(WIN, len(d) + 1):
        w = d.iloc[i - WIN:i]
        m = sm.OLS(w[Y], sm.add_constant(w[xs])).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        row = {"month_end": w.index[-1], "r2": m.rsquared}
        for x in xs:
            row[x] = m.params[x]; row[x + "_se"] = m.bse[x]
        rows.append(row)
    roll[lab] = pd.DataFrame(rows).set_index("month_end")
    roll[lab].round(4).to_csv(f"{OUT}/rolling36_{lab}.csv")

T = pd.concat(tests, ignore_index=True)
T.to_csv(f"{OUT}/break_tests_summary.csv", index=False)

# ---------------- chart 1: rolling real-yield and dollar coefficients + rolling R2 (avg Model A), break dates marked
def tdate(s): return pd.Period(s, freq="M").to_timestamp()
dates_avgA = str(T.loc[T.label == "avg_model0", "dates"].fillna("").iloc[0]).split()   # regime break (section 14)
fig, axs = plt.subplots(3, 1, figsize=(11, 9), dpi=200, sharex=True)
ra = roll["avg_modelA"]; x = [tdate(i) for i in ra.index]
for ax, v, col, title, k in [(axs[0], "C1_real10", "#2a78d6", "Real yield: % gold move per 1 pp rise (36-month window)", 100),
                             (axs[1], "C3_usd", "#eb6834", "Dollar: % gold move per 1% rise (36-month window)", 1)]:
    ax.fill_between(x, k * (ra[v] - 1.96 * ra[v + "_se"]), k * (ra[v] + 1.96 * ra[v + "_se"]), color=col, alpha=0.15, lw=0)
    ax.plot(x, k * ra[v], color=col, lw=2); ax.axhline(0, color="#999", lw=0.8)
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
axs[2].plot(x, ra["r2"], color="#1baf7a", lw=2, label="Model A (avg)")
axs[2].plot([tdate(i) for i in roll["avg_model0"].index], roll["avg_model0"]["r2"], color="#8a8984", lw=1.5, label="Model 0 (avg)")
axs[2].set_title("Share of gold's monthly moves explained (R², 36-month window)", loc="left", fontsize=10, fontweight="bold")
axs[2].legend(frameon=False, fontsize=8); axs[2].set_ylim(0, 1)
for ax in axs:
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    for b in dates_avgA: ax.axvline(tdate(b), color="#1f1f1e", ls="--", lw=1)
fig.text(0.01, 0.005, "Dashed line: Bai–Perron break (Dec 2021, Model 0, monthly-average design); regime 2 starts Jan 2022. Window end date on the x-axis.", fontsize=8, color="#555")
fig.tight_layout(); fig.savefig(f"{OUT}/rolling_coefficients.png", bbox_inches="tight", facecolor="white")

# ---------------- chart 2: sup-F path (where a single break fits best), all four models
fig, ax = plt.subplots(figsize=(11, 4.5), dpi=200)
for lab, col in zip(["avg_model0", "avg_modelA", "end_model0", "end_modelA"], ["#8a8984", "#1baf7a", "#c9a227", "#8e5cd9"]):
    fp = pd.read_csv(f"{OUT}/fpath_{lab}.csv")
    ax.plot([tdate(m) for m in fp.month], fp.F_hac, color=col, lw=1.6, label=lab.replace("_", " · "))
ax.set_ylabel("HAC-robust F statistic for a break at this month")
ax.set_title("Where would a single break fit best? (higher = stronger evidence)", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=8)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.savefig(f"{OUT}/f_path.png", bbox_inches="tight", facecolor="white")

pd.set_option("display.width", 250)
print(T.to_string(index=False))
for lab in ["avg_model0", "avg_modelA", "end_model0", "end_modelA"]:
    for f in [f"bp_dates_{lab}.csv", f"bp_segment_coefs_{lab}.csv"]:
        if os.path.exists(f"{OUT}/{f}"):
            print("\n", f); print(pd.read_csv(f"{OUT}/{f}").to_string(index=False))

# ---------------- before vs after the break: which part of the model changed? (HAC interaction test)
# Regime 2 starts the month after the first significant Bai-Perron break (Model 0, avg design), per section 14.
BREAK = str(T.loc[T.label == "avg_model0", "dates"].iloc[0]).split()[0]
R2START = (pd.Period(BREAK, freq="M") + 1)
seg = []
for (design, mname), xs in MODELS.items():
    d = pd.read_csv(FILES[design], index_col=0).loc["2010-01":"2026-10", [Y] + xs].dropna()
    d.index = pd.PeriodIndex(d.index, freq="M")
    D = (d.index >= R2START).astype(float)
    X = d[xs].copy(); X["post"] = D
    for x in xs: X[x + "_x_post"] = d[x] * D
    m = sm.OLS(d[Y], sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": int(np.floor(4 * (len(d) / 100) ** (2 / 9)))})
    pre = d[D == 0]; post = d[D == 1]
    r2 = lambda s: sm.OLS(s[Y], sm.add_constant(s[xs])).fit().rsquared
    seg.append({"model": f"{design}_{mname}", "variable": "Constant (monthly drift, %)", "before": m.params["const"],
                "after": m.params["const"] + m.params["post"], "change_p": m.pvalues["post"]})
    for x in xs:
        seg.append({"model": f"{design}_{mname}", "variable": LAB[x], "before": m.params[x],
                    "after": m.params[x] + m.params[x + "_x_post"], "change_p": m.pvalues[x + "_x_post"]})
    seg.append({"model": f"{design}_{mname}", "variable": "R² within regime", "before": r2(pre), "after": r2(post), "change_p": np.nan})
    seg.append({"model": f"{design}_{mname}", "variable": "Months", "before": len(pre), "after": len(post), "change_p": np.nan})
S = pd.DataFrame(seg); S[["before", "after"]] = S[["before", "after"]].round(3); S["change_p"] = S["change_p"].round(4)
S.to_csv(f"{OUT}/before_after_break.csv", index=False)
print(f"\nRegime 2 starts {R2START}\n"); print(S.to_string(index=False))
