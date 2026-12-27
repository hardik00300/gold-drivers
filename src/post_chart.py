"""Main chart: gold vs what its old rules implied. Run from project root: python src/post_chart.py
Old rules = monthly gold return on real yield and dollar changes, fitted on 2010-2021 only. Public data: World Bank, FRED."""
import os, numpy as np, pandas as pd, statsmodels.api as sm, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.makedirs("outputs/post", exist_ok=True)
d = pd.read_csv("data/processed/gold_monthly.csv", index_col=0); d.index = pd.PeriodIndex(d.index, freq="M"); xs = ["C1_real10", "C3_usd"]
m = sm.OLS(d.loc[:"2021-12", "gold_ret"], sm.add_constant(d.loc[:"2021-12", xs])).fit()
fit = m.params["const"] + d[xs] @ m.params[xs]; p0 = d.lvl_gold.iloc[0] / np.exp(d.gold_ret.iloc[0] / 100)
imp = p0 * np.exp(fit.cumsum() / 100)
s = pd.Period("2021-12", "M"); imp2 = d.lvl_gold[s] * np.exp(fit[s + 1:].cumsum() / 100)          # restarted from the actual Dec 2021 price
x = d.index.to_timestamp(); INK, MUT, GOLD, BLUE = "#1c1b18", "#66625a", "#b8860b", "#2a78d6"
fig, ax = plt.subplots(figsize=(8, 8), dpi=200); fig.subplots_adjust(left=.1, right=.95, top=.80, bottom=.13)
ax.plot(x, d.lvl_gold, color=GOLD, lw=2.6); k = d.index <= s
ax.plot(x[k], imp[k], color=BLUE, lw=2); ax.plot([s.to_timestamp(), *imp2.index.to_timestamp()], [d.lvl_gold[s], *imp2], color=BLUE, lw=2)
ax.axvline(s.to_timestamp(), color=MUT, lw=1, ls=(0, (4, 3))); ax.text(pd.Timestamp("2021-09-01"), 4700, "The rules change,\nend of 2021", ha="right", va="top", fontsize=11, color=MUT)
ax.text(pd.Timestamp("2025-03-01"), 3550, "Actual gold", ha="right", fontsize=12.5, color=INK, fontweight="bold"); ax.text(pd.Timestamp("2022-11-01"), 1000, "What yields and the\ndollar implied", va="top", fontsize=12.5, color=INK, fontweight="bold")
for v, c in ((d.lvl_gold.iloc[-1], GOLD), (imp2.iloc[-1], BLUE)): ax.scatter(x[-1], v, s=45, color=c, zorder=5); ax.annotate(f"${v:,.0f}", (x[-1], v), xytext=(8, 0), textcoords="offset points", ha="left", va="center", fontsize=12, fontweight="bold", color=INK)
ax.set_ylim(0, 5400); ax.set_xlim(pd.Timestamp("2009-07-01"), pd.Timestamp("2028-04-01")); ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(2010, 2027, 2)], range(2010, 2027, 2)); ax.yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}"); ax.grid(axis="y", color="#e6e3db", lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0, labelsize=11, colors=MUT)
for sp in ax.spines.values(): sp.set_visible(False)
fig.text(.04, .935, "Gold stopped following its old rules", fontsize=20, fontweight="bold", color=INK); fig.text(.04, .855, "Gold price per ounce, against what US real yields and the dollar\nwould have implied, 2010 to October 2026", fontsize=12.5, color=MUT, linespacing=1.4)
fig.text(.04, .03, "Old rules: monthly link between gold, the 10-year US real yield and the dollar, measured on 2010 to 2021 and restarted\nfrom the actual price in December 2021. Monthly average prices. Data: World Bank, Federal Reserve (FRED). Not advice.", fontsize=8.6, color=MUT, linespacing=1.4)
fig.savefig("outputs/post/gold_old_rules.png", facecolor="white")
print("Dec21", d.lvl_gold[s].round(0), "actual end", d.lvl_gold.iloc[-1].round(0), d.index[-1], "implied end", imp2.iloc[-1].round(0), "R2", round(m.rsquared, 2), "months", len(d[:s]), "peak", d.lvl_gold.max().round(0), d.lvl_gold.idxmax(), m.params.round(3).to_dict())
