"""
Every number for the write-up, read straight from the results (nothing typed by hand).
Run last, from the project root:  python src/claims_table.py      Output: outputs/claims_table.csv
"""
import pandas as pd
r = lambda f, **k: pd.read_csv(f"outputs/{f}.csv", **k)
m = pd.read_csv("data/processed/gold_monthly.csv", index_col=0); L = []
def add(claim, number, source, strength): L.append(dict(claim=claim, number=number, source=source, strength=strength))
for a, b in (("2010-01", "2019-12"), ("2022-01", "2026-10")):
    t = m.loc[a:b]; u = t[(t.C1_real10 < 0) & (t.C3_usd < 0)]
    add(f"Gold rose when real yield and dollar both fell, {a[:4]}-{b[:4]}", f"{(u.gold_ret > 0).mean():.0%} of {len(u)} months (any month: {(t.gold_ret > 0).mean():.0%})", "gold_monthly.csv", "solid")
b = r("stage2a/break_tests_summary"); add("Break date", f"{b.supF_hac_date.min()} to {b.supF_hac_date.max()}, {int((b.supF_hac_p < .05).sum())} of 4 models", "stage2a", "solid")
s = r("stage2a/before_after_break"); s = s[s.model == "end_model0"].set_index("variable"); c = s.index[s.index.str.startswith("Constant")][0]
add("Unexplained drift per month, before and after (month-end)", f"{s.at[c, 'before']:.1f}% to {s.at[c, 'after']:.1f}%", "stage2a", "solid")
q = r("stage13/buyer_model").iloc[1]; add("Quarterly moves explained after 2022, without and with buyers", f"{q.r2_rates_dollar:.0%} to {q.r2_with_buyers:.0%} (adjusted {q.adjusted_r2:.0%}, left-out quarters {q.leave_one_out_r2_with_buyers:.0%}, {int(q.quarters)} quarters)", "stage13", "solid, not causal")
k = r("stage2_checks/B_cb_sources_sensitivity"); k = k[k.source == "WGC total"]; add("Central bank buying per quarter, before and after 2022", f"{k.avg_tonnes_per_quarter.iloc[0]:.0f} to {k.avg_tonnes_per_quarter.iloc[1]:.0f} t", "stage2_checks", "solid")
add("Central bank extra buying per 5% fall", f"{k.extra_t_per_5pct_fall_from_high.iloc[0]:+.0f} to {k.extra_t_per_5pct_fall_from_high.iloc[1]:+.0f} t", "stage2_checks", "signs of")
e = r("stage8/event_day_effects"); e = e[(e.rate == "10y real yield") & (e.events == "FOMC + CPI days")]; add("Gold on Fed and CPI days per +0.10 point real yield, before and after 2022", f"{e.Rigobon_per_10bp.iloc[0]:.2f}% and {e.Rigobon_per_10bp.iloc[1]:.2f}%", "stage8", "solid")
h = r("stage6a/h7_test").iloc[0]; add("Direction right given yield and dollar moves, 2020-26", f"up calls {h['hit_rate_when_p>0.5']:.0%}, down calls {h['hit_rate_when_p<0.5 (gold fell)']:.0%} ({int(h.test_months)} months)", "stage6a", "solid")
i = r("stage11/A_h4_summary", index_col=0).iloc[:, 0]; add("India premium per 1 point of duty", f"{float(i.level_passthrough_per_1pt_duty):.2f} points", "stage11", "solid")
z = r("stage11/C_return_split").iloc[-1]; x = lambda v: 2.718281828 ** (v / 100); add(f"Rupee gold, {z['from']} to {z['to']}", f"{x(z.rupee_gold):.1f}x = world {x(z.world_gold_usd):.1f}x, rupee {x(z.rupee_fall):.1f}x, duty {x(z.duty):.2f}x", "stage11", "solid")
a = r("stage12/A_range_backtest").iloc[0]; add("Forecast range: share of months inside the 80% and 90% range", f"{a.inside_80pct_band:.0%} and {a.inside_90pct_band:.0%}", "stage12", "solid")
g = r("stage7/signal_test_monthly"); hi = g.crash_score >= 2; add("Crash score 2+ before big falls, and in other months", f"{int(hi[g.big_fall == 1].sum())} of {int(g.big_fall.sum())}, and {hi[g.big_fall == 0].mean():.0%}", "stage7", "signs of")
T = pd.DataFrame(L); T.to_csv("outputs/claims_table.csv", index=False); pd.set_option("display.width", 230, "display.max_colwidth", 110); print(T.to_string(index=False))
