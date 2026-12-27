"""
Stage 12 (Amendment 13): makes the monthly gold forecast page.
Run from project root, after get_data.py:
    python src/stage12_forecast.py 2027-01            live forecast for January 2027 (made from the 31 Dec close; never overwritten)
    python src/stage12_forecast.py 2026-12 practice   practice page, not part of the live log
Outputs: outputs/stage12/live/<month>.html and .json   (or outputs/stage12/practice/)
"""
import os, sys, io, json, runpy, contextlib, warnings
from datetime import datetime
import numpy as np
import pandas as pd
import statsmodels.api as sm
warnings.filterwarnings("ignore")

MON = pd.Period(sys.argv[1], "M"); LIVE = "practice" not in sys.argv[2:]; BASE = MON - 1
DIR = f"outputs/stage12/{'live' if LIVE else 'practice'}"; os.makedirs(DIR, exist_ok=True)
if LIVE and os.path.exists(f"{DIR}/{MON}.json"): sys.exit(f"The live forecast for {MON} already exists and is never edited.")
os.environ["GOLD_NOW"] = str(BASE); os.environ["GOLD_STAGE7_OUT"] = "outputs/stage12/_work"
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path("src/stage7_extremes.py", run_name="stage7")
g, r1, me, vol, FAC, rd = (ns[k] for k in ("g", "r1", "me", "vol", "FAC", "rd"))
if g.index.max() < (BASE + 1).to_timestamp(): sys.exit(f"Gold data ends {g.index.max().date()}: {BASE} is not complete. Run get_data.py after the month ends.")
px, px_date = float(me[BASE]), g[g.index.to_period("M") == BASE].index.max().date()

# 1. range: plain history (version R0, chosen by the backtest rule); R2 kept as a silent comparison in the log
h = r1.loc["2000-09":BASE].dropna(); qs = [.05, .10, .50, .90, .95]
R0 = np.quantile(h, qs); R2 = np.quantile((r1 / vol.shift(1)).loc["2000-09":BASE].dropna(), qs) * vol[BASE]
usd = lambda pct: round(px * (1 + pct / 100))
# 2. crash score, latest factor values up to 3 months old (Stage 7 rule)
sc = ns["now_scores"]; score, n = sc["crash_score_now"], sc["crash_factors_with_zone_and_data"]
cz = ns["cmp_"]; on = [f.split(" ", 1)[1] for f in cz.index[cz["now in crash zone"].apply(lambda v: v is True)]]
stale = [f"{f.split(' ', 1)[1]} ({cz.at[f, 'as of']})" for f in cz.index if cz.at[f, "crash zone"] and cz.at[f, "as of"] != str(BASE)]
PLAIN = {"F1": "real yields moving sharply", "F2": "real yield level", "F3": "dollar moving sharply", "F4": "stock market fear (VIX)", "F5": "gold far from its yearly average", "F6": "gold already sliding", "F7": "large price swings",
         "F8": "futures positioning", "F9": "heavy Western ETF buying", "F10": "central banks buying faster than usual", "F11": "China premium", "F12": "geopolitical shock", "F13": "financial stress"}
key = lambda f: f.split(" ", 1)[0]
on = [PLAIN[key(f)] for f in cz.index[cz["now in crash zone"].apply(lambda v: v is True)]]
stale = [f"{PLAIN[key(f)]} ({pd.Period(cz.at[f, 'as of'], 'M').strftime('%b %Y')})" for f in cz.index if cz.at[f, "crash zone"] and cz.at[f, "as of"] != str(BASE)]
level = "Lower than usual" if score == 0 else "Normal" if score == 1 else "Higher than usual"
hot = vol[BASE] / vol.loc["2000-12":BASE].median()
# 3. scenarios: old rules, new rules, average
ml = lambda s: s.groupby(s.index.to_period("M")).last()
d = pd.DataFrame({"g": 100 * np.log(ml(rd("yahoo_gld_long.csv", "close"))).diff(), "ry": 100 * ml(rd("fred_DFII10_long.csv", "DFII10")).diff(),
                  "usd": 100 * np.log(ml(rd("fred_DTWEXBGS_long.csv", "DTWEXBGS"))).diff()}).dropna().loc["2010-01":BASE]
def rule(s):
    m = sm.OLS(s.g, sm.add_constant(s[["ry", "usd"]])).fit()
    return lambda ry, u: (lambda f: (float((m.resid > -f).mean()), float(f)))(m.params["const"] + m.params.ry * ry + m.params.usd * u)
old, new = rule(d.loc[:"2021-12"]), rule(d.loc["2022-01":]); SCN = []
for ry in (-25, 0, 25):
    for u in (-1.5, 0, 1.5):
        a, b = old(ry, u), new(ry, u); SCN.append({"real_yield_bp": ry, "dollar_pct": u, "old": a[0], "new": b[0], "chance_up": (a[0] + b[0]) / 2, "avg_move": (a[1] + b[1]) / 2})
# 4. Fed line
ev = pd.read_csv("data/raw/manual_event_dates.csv", parse_dates=["date"]); fd = ev[(ev.event == "FOMC") & (ev.date.dt.to_period("M") == MON)].date
M9 = pd.read_csv("outputs/stage9/fomc_meetings_2004_2026.csv"); M9 = M9[pd.to_datetime(M9.date) < px_date.strftime("%Y-%m-%d")]
fed = [{"surprise": s, "meetings": int(len(x)), "avg_2day": float(x.gold_0_1.mean()), "fell": float((x.gold_0_1 < 0).mean())} for s in ("dovish", "in line", "hawkish") for x in [M9[M9.surprise == s]]]

J = {"month": str(MON), "type": "live" if LIVE else "practice", "made_at": datetime.now().isoformat(timespec="minutes"), "start_price": round(px, 1), "start_date": str(px_date),
     "band80": [usd(R0[1]), usd(R0[3])], "band90": [usd(R0[0]), usd(R0[4])], "shadow_vol_band80": [usd(R2[1]), usd(R2[3])], "shadow_vol_band90": [usd(R2[0]), usd(R2[4])],
     "big_fall_line_pct": round(float(h.quantile(.10)), 2), "crash_score": score, "crash_factors": n, "crash_level": level, "factors_on": on, "older_inputs": stale, "volatility_vs_normal": round(float(hot), 2),
     "scenarios": [{k: round(v, 3) for k, v in s.items()} for s in SCN], "fomc_date": [str(x.date()) for x in fd], "fed": fed}
json.dump(J, open(f"{DIR}/{MON}.json", "w"), indent=1)

lo, hi = usd(R0[0]), usd(R0[4]); span0, span1 = lo - .12 * (hi - lo), hi + .12 * (hi - lo); X = lambda v: 100 * (v - span0) / (span1 - span0)
def cell(s):
    p = s["chance_up"]; k = min(1, abs(p - .5) / .5) * .55; c = "37,107,190" if p >= .5 else "196,84,48"
    return f'<td style="background:rgba({c},{k:.2f})"><b>{p:.0%}</b><span>{s["avg_move"]:+.1f}%</span></td>'
grid = "".join(f'<tr><th scope="row">{lab}</th>' + "".join(cell(s) for s in SCN if s["real_yield_bp"] == ry) + "</tr>" for ry, lab in ((-25, "Real yields fall 0.25"), (0, "Real yields flat"), (25, "Real yields rise 0.25")))
name = MON.strftime("%B %Y")
fedhtml = "" if fd.empty else f'''<section><h2>Fed meeting on {fd.iloc[0].day} {fd.iloc[0]:%B}</h2><p>What matters is the surprise, not the decision. Gold's average move over two days at past meetings since 2004:</p>
<table class="plain"><tr><th>Surprise</th><th>Gold, 2 days</th><th>Gold fell</th><th>Meetings</th></tr>{"".join(f"<tr><td>{f['surprise'].capitalize()}</td><td>{f['avg_2day']:+.1f}%</td><td>{f['fell']:.0%} of the time</td><td>{f['meetings']}</td></tr>" for f in fed)}</table>
<p class="note">One meeting can carry two opposite surprises, as on 9 December 2026. The table cannot show that.</p></section>'''
banner = "" if LIVE else '<p class="banner">Practice page. Built after the month began, so it does not count in the live record.</p>'
html = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Gold outlook {name}</title>
<style>:root{{--ink:#1c1b18;--mut:#66625a;--line:#dcd8ce;--bg:#fbfaf7;--gold:#a87b16}}*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{max-width:760px;margin:0 auto;padding:36px 20px 48px}}h1{{font-size:30px;line-height:1.15;margin:0 0 4px}}h2{{font-size:18px;margin:0 0 8px}}p{{margin:0 0 10px}}section{{border-top:1px solid var(--line);padding:22px 0 12px}}.sub,.note{{color:var(--mut);font-size:14px}}
.big{{font-size:28px;font-weight:650;margin:2px 0 6px;font-variant-numeric:tabular-nums}}.banner{{background:#f3e7c8;padding:10px 14px;border-radius:6px;font-size:14px;margin:16px 0}}
.bar{{position:relative;height:84px;margin:14px 0 6px}}.bar i{{position:absolute;top:30px;height:18px;border-radius:3px}}.bar b{{position:absolute;font-size:12.5px;font-weight:500;transform:translateX(-50%);white-space:nowrap;font-variant-numeric:tabular-nums}}
.wrap{{overflow-x:auto}}table{{border-collapse:separate;border-spacing:4px;width:100%;font-variant-numeric:tabular-nums}}th{{font-weight:500;font-size:14px;text-align:left;color:var(--mut)}}table{{table-layout:fixed}}td{{padding:10px;border-radius:5px;text-align:center}}td b{{display:block;font-size:19px}}td span{{font-size:13px}}
.plain{{border-spacing:0}}.plain td,.plain th{{text-align:left;padding:7px 8px 7px 0;border-bottom:1px solid var(--line);border-radius:0}}</style><main>
<h1>Gold outlook, {name}</h1><p class="sub">From the {px_date.day} {px_date:%B %Y} futures close of ${px:,.0f} an ounce. Made {datetime.now().day} {datetime.now():%B %Y}.</p>{banner}
<section><h2>Where gold is likely to end the month</h2><p class="big">${J["band80"][0]:,} to ${J["band80"][1]:,}</p><p>In 8 of 10 past months, gold's move would have kept it in this range. For 9 of 10, it is ${lo:,} to ${hi:,}.</p>
<div class="bar" role="img" aria-label="80 and 90 percent price ranges"><i style="left:{X(lo)}%;width:{X(hi)-X(lo)}%;background:#ead9ab"></i><i style="left:{X(J["band80"][0])}%;width:{X(J["band80"][1])-X(J["band80"][0])}%;background:#cfa63f"></i><i style="left:{X(px)}%;width:2px;top:24px;height:30px;background:var(--ink)"></i>
<b style="left:{X(px)}%;top:0">start ${px:,.0f}</b><b style="left:{X(J["band80"][0])}%;top:56px">${J["band80"][0]:,}</b><b style="left:{X(J["band80"][1])}%;top:56px">${J["band80"][1]:,}</b></div>
<p class="note">{f"Gold has been swinging about {hot:.1f} times as much as usual lately, so a break of this range is more likely than normal." if hot > 1.3 else "Recent swings are about normal."}</p></section>
<section><h2>Risk of a big fall</h2><p class="big">{level}</p><p>{score} of {n} warning signs are on{": " + ", ".join(on) if on else ""}. A big fall means more than {abs(J["big_fall_line_pct"]):.1f}% in the month.</p>
<p class="note">Shown as a level, not a percentage, because the percentages did not pass testing.{" Older inputs used: " + "; ".join(stale) + "." if stale else ""}</p></section>
<section><h2>If interest rates and the dollar move</h2><p>Chance that gold rises in the month, and its average move.</p><div class="wrap"><table><tr><th></th><th>Dollar falls 1.5%</th><th>Dollar flat</th><th>Dollar rises 1.5%</th></tr>{grid}</table></div>
<p class="note">Average of the 2010–21 and post-2022 rules. Real yields are 10-year US yields after inflation, in percentage points. This says what happens if they move, not that they will.</p></section>{fedhtml}
<section><h2>What this page does not say</h2><p>It makes no call on whether gold will rise or fall. In testing, that could not be predicted from public data. These are odds from past months, not investment advice.</p></section></main></html>'''
open(f"{DIR}/{MON}.html", "w", encoding="utf-8").write(html)
print(f"Saved {DIR}/{MON}.html"); print(json.dumps({k: J[k] for k in J if k not in ("scenarios", "fed")}, indent=1)); print(pd.DataFrame(SCN).round(2).to_string(index=False)); print(pd.DataFrame(fed).round(2))
