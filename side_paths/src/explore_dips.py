"""
Exploratory (not pre-registered): central bank dip-buying and direction odds by drawdown.
Run from project root: python side_paths/src/explore_dips.py
"""
import numpy as np, pandas as pd
import os
OUT = "side_paths/outputs/dips"; os.makedirs(OUT, exist_ok=True)
# ---------- gold monthly average (World Bank), 1975 onwards (free market era)
g = pd.read_csv("data/raw/wb_gold_monthly.csv"); g = pd.Series(g.Price.values, index=pd.PeriodIndex(g.Date, freq="M")).loc["1975-01":"2026-10"]
dd12 = 100 * (g / g.rolling(12).max() - 1)          # % below the highest monthly average of the last 12 months
# ---------- A. central bank reported buying vs drawdown (IMF IFS via WGC), 2002-2026
m = pd.read_excel("data/raw/manual_wgc_central_banks.xlsx", sheet_name="Monthly", header=None)
m = m.loc[:, m.iloc[0].notna()]
cb = m.iloc[1:].set_index(0).iloc[:, 1:]; cb.columns = pd.to_datetime(m.iloc[0, 2:].values).to_period("M")
cb = cb.apply(pd.to_numeric, errors="coerce").drop(index=["Turkey*"], errors="ignore")
tot, rep = cb.sum(min_count=1), cb.notna().sum()
bad = (rep < 0.85 * rep.rolling(12, min_periods=6).median().shift(1)) | (abs((tot - tot.median()) / (tot.quantile(.75) - tot.quantile(.25))) > 5)
tot = tot.where(~bad).loc["2002-01":"2026-07"]
excess = tot - tot.rolling(12, min_periods=6).mean().shift(1)     # buying vs its own recent pace (removes the level shift)
A = pd.DataFrame({"cb_t": tot, "cb_excess_t": excess, "dd12": dd12.reindex(tot.index)}).dropna()
bins = [-100, -10, -5, -2, -0.0001, 0.0001]; labels = ["more than 10% below", "5-10% below", "2-5% below", "0-2% below", "at 12-month high"]
A["bucket"] = pd.cut(A.dd12, bins=bins, labels=labels)
A["period"] = np.where(A.index.year >= 2022, "2022-2026", "2002-2021")
ta = A.groupby(["period", "bucket"], observed=True).agg(months=("cb_t", "size"), avg_tonnes=("cb_t", "mean"),
        avg_vs_own_recent_pace_t=("cb_excess_t", "mean"), pct_months_above_recent_pace=("cb_excess_t", lambda s: 100 * (s > 0).mean())).round(1)
ta.to_csv(f"{OUT}/cb_buying_by_drawdown.csv")
# ---------- B. direction odds by drawdown: monthly 1975-2026
fwd1 = 100 * np.log(g.shift(-1) / g); fwd3 = 100 * np.log(g.shift(-3) / g); fwd6 = 100 * np.log(g.shift(-6) / g)
B = pd.DataFrame({"dd12": dd12, "f1": fwd1, "f3": fwd3, "f6": fwd6}).dropna()
B["bucket"] = pd.cut(B.dd12, bins=[-100, -20, -10, -5, -0.0001, 0.0001], labels=["more than 20% below", "10-20% below", "5-10% below", "0-5% below", "at 12-month high"])
def odds(df):
    return pd.Series({"months": len(df), "P_up_1m": 100 * (df.f1 > 0).mean(), "P_up_3m": 100 * (df.f3 > 0).mean(),
                      "P_up_6m": 100 * (df.f6 > 0).mean(), "avg_6m_return": df.f6.mean()})
B["era"] = np.select([B.index.year < 2002, B.index.year < 2022], ["1975-2001", "2002-2021"], "2022-2026")
tb_all = B.groupby("bucket", observed=True).apply(odds).round(1)
tb_era = B.groupby(["era", "bucket"], observed=True).apply(odds).round(1)
base = odds(B).round(1)
tb_all.to_csv(f"{OUT}/odds_by_drawdown_1975_2026.csv"); tb_era.to_csv(f"{OUT}/odds_by_drawdown_by_era.csv")
pd.set_option("display.width", 220)
print("A. Central bank reported buying by how far gold is below its 12-month high"); print(ta.to_string())
print("\nB. Odds gold is higher 1/3/6 months later, by drawdown, 1975-2026 (base rates:", base.to_dict(), ")"); print(tb_all.to_string())
print("\nBy era:"); print(tb_era.to_string())
