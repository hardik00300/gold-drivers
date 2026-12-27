"""Charts for the write-up, in the same style as the study's other charts.
Run from the project root after stage2b: python src/post_chart.py   (writes charts/)"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "charts"; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 13, "axes.titlelocation": "left"})
BLUE, GOLD, NOTE = "#2a78d6", "#c9a227", "#5f5e5a"


def save(fig, name, note):
    fig.tight_layout(rect=(0, .07, 1, 1)); fig.text(.012, .018, note, fontsize=8.5, color=NOTE, linespacing=1.4)
    fig.savefig(f"{OUT}/{name}.png", dpi=200, facecolor="white")


def end_label(ax, s, x, text, c):
    ax.annotate(text, (x, s), xytext=(6, 0), textcoords="offset points", va="center", fontweight="bold", color=c)


# 1. volatility of gold and global stocks (ACWI, the ETF that tracks the MSCI ACWI index)
ret = lambda f: np.log(pd.read_csv(f"data/raw/{f}.csv", parse_dates=["date"]).set_index("date").close.dropna()).diff()
vol = lambda s: s.rolling(250).std() * 252 ** .5 * 100
g, sp = vol(ret("yahoo_gold_futures_long")).loc["2007":].dropna(), vol(ret("yahoo_acwi_long")).dropna()
fig, ax = plt.subplots(figsize=(10, 5.6)); ax.plot(g, color=GOLD, lw=2, label="Gold"); ax.plot(sp, color=BLUE, lw=1.6, label="Global stocks (MSCI ACWI ETF)")
ax.set_ylim(0, 55); ax.set_ylabel("annualised volatility, %"); ax.set_title("Volatility of daily price changes, past 250 trading days"); ax.legend(frameon=False, loc="upper right")
for s, c in ((g, GOLD), (sp, BLUE)): end_label(ax, s.iloc[-1], s.index[-1], f"{s.iloc[-1]:.0f}%", c)
save(fig, "safe_haven", "Gold: COMEX front-month futures. Global stocks: iShares MSCI ACWI ETF, price only, shown from 2009. To 24 Dec 2026. Data: Yahoo Finance.")
print("volatility", round(g.iloc[-1], 1), round(sp.iloc[-1], 1))

# 2. gold vs the price implied by its 2010-21 relationship
d = pd.read_csv("data/processed/gold_monthly.csv", index_col=0); d.index = pd.PeriodIndex(d.index, freq="M"); xs = ["C1_real10", "C3_usd"]; s = pd.Period("2021-12", "M")
m = sm.OLS(d.loc[:s, "gold_ret"], sm.add_constant(d.loc[:s, xs])).fit(); fit = m.params["const"] + d[xs] @ m.params[xs]
imp = d.lvl_gold.iloc[0] / np.exp(d.gold_ret.iloc[0] / 100) * np.exp(fit.cumsum() / 100)
imp[s:] = d.lvl_gold[s] * np.exp((fit[s:].cumsum() - fit[s]) / 100); x = d.index.to_timestamp()
fig, ax = plt.subplots(figsize=(10, 5.6)); ax.plot(x, d.lvl_gold, color=GOLD, lw=2.2, label="Gold, actual"); ax.plot(x, imp, color=BLUE, lw=1.9, label="Implied by real yields and the dollar (2010–21 coefficients)")
ax.axvline(s.to_timestamp(), color="black", ls="--", lw=1.1); ax.text(pd.Timestamp("2021-10-01"), 3300, "break: Dec 2021", ha="right")
ax.set_ylim(0, 5400); ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}"); ax.set_ylabel("$ per ounce"); ax.set_title("Gold vs the price its 2010–21 relationship implies"); ax.legend(frameon=False, loc="upper left")
for z, c in ((d.lvl_gold, GOLD), (imp, BLUE)): end_label(ax, z.iloc[-1], x[-1], f"${z.iloc[-1]:,.0f}", c)
save(fig, "gold_old_rules", "Monthly averages to Oct 2026. The implied path restarts from the actual price in Dec 2021. An estimate. Data: World Bank, FRED.")
print("implied", round(imp.iloc[-1]))

# 3. quarterly moves: model with and without buyers
A = ["real_yield", "dollar"]; B = A + ["etf_west", "etf_asia", "bar_coin", "cb", "jewellery"]
q = pd.read_csv("outputs/stage2b/quarterly_data.csv", index_col=0).loc["2022Q1":].dropna(subset=["gold_ret"] + B); n = np.arange(len(q))
f = {k: sm.OLS(q.gold_ret, sm.add_constant(q[c])).fit() for k, c in (("Rates and the dollar", A), ("Rates, the dollar and buyers", B))}
fig, ax = plt.subplots(figsize=(10, 5.6)); ax.axhline(0, color="#bbbbbb", lw=.9); ax.bar(n, q.gold_ret, color="#d6d3ca", width=.72, label="Gold, actual")
for (k, o), c in zip(f.items(), (BLUE, GOLD)): ax.plot(n, o.fittedvalues, color=c, lw=2.2, marker="o", ms=5, label=f"{k} (R² = {o.rsquared:.2f})")
ax.set_xticks(n[::2], [str(i).replace("Q", " Q") for i in q.index[::2]], fontsize=9.5); ax.set_ylabel("% change in the quarter")
ax.set_title("Gold's quarterly moves: model with and without buyers, 2022–26"); ax.legend(frameon=False, loc="upper left")
save(fig, "who_is_buying", f"Same-quarter fit, {len(q)} quarters; adjusted R² with buyers = {f['Rates, the dollar and buyers'].rsquared_adj:.2f}. Not a forecast and not proof of cause.\n"
     "Buyers: central banks, Western and Asian ETFs, bar and coin, jewellery. Data: World Gold Council, Metals Focus, FRED.")
print({k: round(o.rsquared, 3) for k, o in f.items()})
