"""
Stage 10 (Amendment 11, docs/preregistration.md section 22): December 2026 live test of predictions saved on 7-8 Dec.
Run from project root:  python src/stage10_december_live.py part1      (after data to ~24 Dec)
                        python src/stage10_december_live.py part2      (after the 31 Dec close)
Part 1 uses the Stage 9 rules unchanged. Outputs: outputs/stage10/
"""
import os, sys
import numpy as np
import pandas as pd

RAW, OUT = "data/raw", "outputs/stage10"; os.makedirs(OUT, exist_ok=True)
PART = sys.argv[1] if len(sys.argv) > 1 else "part1"
rd = lambda f, c: pd.read_csv(f"{RAW}/{f}", na_values=".", parse_dates=["date"]).set_index("date")[c].astype(float).dropna().sort_index()
g = rd("yahoo_gold_futures_long.csv", "close"); gld = rd("yahoo_gld_long.csv", "close")
dff, y2, ry = rd("fred_DFF_long.csv", "DFF"), rd("fred_DGS2_long.csv", "DGS2"), rd("fred_DFII10_long.csv", "DFII10")
usd = rd("fred_DTWEXBGS_long.csv", "DTWEXBGS")

if PART == "part1":
    d0 = pd.Timestamp("2026-12-09"); i0 = g.index.get_loc(d0)
    before = dff[(dff.index < d0)].tail(5).mean(); after = dff[dff.index > d0].head(5).mean()
    chg = np.round((after - before) / 0.25) * 0.25
    dy2 = round(100 * (y2[d0] - y2[y2.index < d0].iloc[-1]), 1); dry = 100 * (ry[d0] - ry[ry.index < d0].iloc[-1])
    dusd = 100 * (usd[d0] / usd[usd.index < d0].iloc[-1] - 1) if d0 in usd.index else np.nan
    decision = "hike" if chg > 0 else "cut" if chg < 0 else "hold"
    surprise = "hawkish" if dy2 > 5 else "dovish" if dy2 < -5 else "in line"
    r = lambda a, b: 100 * (g.iloc[i0 + b] / g.iloc[i0 + a] - 1) if i0 + b < len(g) else np.nan
    res = {"meeting": "2026-12-09", "fed_funds_before_pct": round(before, 2), "fed_funds_after_pct": round(after, 2),
           "decision": decision, "rate_change_pp": chg, "y2_change_bp": round(dy2, 1), "real_yield_change_bp": round(dry, 1),
           "dollar_change_pct": round(dusd, 2), "surprise": surprise,
           "gold_2day_pct (8 Dec close to 10 Dec close)": round(r(-1, 1), 2), "gold_day0_pct": round(r(-1, 0), 2),
           "gold_to_latest_pct": round(100 * (g.iloc[-1] / g.iloc[i0 - 1] - 1), 2), "latest_date": str(g.index[-1].date()),
           "GLD_day0_pct": round(100 * (gld[d0] / gld[gld.index < d0].iloc[-1] - 1), 2),
           "futures_close_8dec": round(g.iloc[i0 - 1], 1), "futures_close_10dec": round(g.iloc[i0 + 1], 1), "futures_latest": round(g.iloc[-1], 1)}
    M = pd.read_csv("outputs/stage9/fomc_meetings_2004_2026.csv")
    cell = M[(M.decision == decision) & (M.surprise == surprise)]
    res |= {"stage9_cell_meetings": len(cell), "stage9_cell_avg_2day_pct": round(cell.gold_0_1.mean(), 2),
            "stage9_cell_share_negative": round((cell.gold_0_1 < 0).mean(), 2),
            "stage9_cell_range_pct": f"{cell.gold_0_1.min():.2f} to {cell.gold_0_1.max():.2f}",
            "inside_cell_range": bool(cell.gold_0_1.min() <= r(-1, 1) <= cell.gold_0_1.max()),
            "same_sign_as_cell_average": bool(np.sign(r(-1, 1)) == np.sign(cell.gold_0_1.mean()))}
    pd.Series(res).to_csv(f"{OUT}/part1_dec9_fomc.csv")
    daily = pd.DataFrame({"gold_futures": g, "y2": y2, "real_yield": ry, "fed_funds": dff}).loc["2026-11-30":]
    daily.round(3).to_csv(f"{OUT}/part1_daily_dec2026.csv")
    for k, v in res.items(): print(f"{k}: {v}")
    print(daily.round(2).to_string())
