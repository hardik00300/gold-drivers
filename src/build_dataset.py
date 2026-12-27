"""
Build the clean monthly datasets from data/raw.

Run from the project root:  python src/build_dataset.py
Outputs:
    data/processed/gold_monthly.csv       AVERAGE design (main): gold = monthly average; daily/weekly series averaged in the month
    data/processed/gold_monthend.csv      MONTH-END design (parallel): gold = GLD last close; daily/weekly series = last value in month
    data/processed/data_dictionary.csv    source, units, transformation, release lag, role
Rules (pre-registered):
    - one design is used consistently for every daily/weekly series
    - monthly-only series (CPI, fed funds, uncertainty indices, OECD bond yields) are whole-month values in both designs
    - ETF holdings (WGC) are month-end stocks in both designs; their monthly change is the flow
    - no interpolation; missing months stay missing
Amendment 1 (29 Nov 2026): new candidates N1-N7 and the circular block X1-X3.
"""
import os
import numpy as np
import pandas as pd

RAW, OUT = "data/raw", "data/processed"
os.makedirs(OUT, exist_ok=True)
START, END = "2009-09", "2026-10"          # three extra months so Jan-2010 momentum can be computed
idx = pd.period_range(START, END, freq="M")


def _clean(df, col, date):
    s = df[[date, col]].copy()
    s[date] = pd.to_datetime(s[date])
    s[col] = pd.to_numeric(s[col], errors="coerce")
    return s.dropna()


def monthly_mean(df, col, date="date"):
    s = _clean(df, col, date)
    return s.groupby(s[date].dt.to_period("M"))[col].mean()


def monthly_last(df, col, date="date"):
    s = _clean(df, col, date).sort_values(date)
    return s.groupby(s[date].dt.to_period("M"))[col].last()


def last5_mean(df, col, date="date"):
    """Mean of the last 5 observations in each month (month-end design for noisy daily premiums)."""
    s = _clean(df, col, date).sort_values(date)
    return s.groupby(s[date].dt.to_period("M"))[col].apply(lambda x: x.tail(5).mean())


def monthly_series(df, col, date="date"):
    return pd.Series(pd.to_numeric(df[col], errors="coerce").values, index=pd.PeriodIndex(df[date], freq="M"))


fred = lambda sid: pd.read_csv(f"{RAW}/fred_{sid}.csv")
dlog = lambda s: 100 * np.log(s).diff()
dbp = lambda s: 100 * s.diff()


def build(design):
    agg = monthly_mean if design == "avg" else monthly_last
    L, D = {}, []

    def add(name, level, desc, source, unit, transform, lag, role):
        L[name] = level.reindex(idx)
        D.append(dict(name=name, design=design, description=desc, source=source, unit=unit,
                      transform=transform, release_lag=lag, role=role))

    # ---------------- dependent variable
    if design == "avg":
        g = pd.read_csv(f"{RAW}/wb_gold_monthly.csv")
        add("gold", monthly_series(g, "Price", "Date"), "Gold price, monthly average (LBMA-based)",
            "World Bank Pink Sheet via datasets/gold-prices", "US$/oz", "100*dlog", "0", "dependent")
    else:
        add("gold", monthly_last(pd.read_csv(f"{RAW}/yahoo_gld.csv"), "close"),
            "SPDR Gold Shares (GLD), last close of month; tracks LBMA price less 0.40%/yr fee",
            "Yahoo GLD", "US$/share", "100*dlog", "0", "dependent")

    # ---------------- original candidates C1-C12
    add("C1_real10", agg(fred("DFII10"), "DFII10"), "10y TIPS real yield", "FRED DFII10", "%", "diff x100 (bp)", "0", "candidate")
    add("C2_bei10", agg(fred("T10YIE"), "T10YIE"), "10y breakeven inflation", "FRED T10YIE", "%", "diff x100 (bp)", "0", "candidate")
    add("C3_usd", agg(fred("DTWEXBGS"), "DTWEXBGS"), "Broad trade-weighted dollar", "FRED DTWEXBGS", "index", "100*dlog", "0", "candidate")
    add("C4_fedfunds", monthly_series(fred("FEDFUNDS"), "FEDFUNDS"), "Effective fed funds rate (monthly avg)", "FRED FEDFUNDS", "%", "diff x100 (bp)", "0", "candidate")
    add("C5_y2", agg(fred("DGS2"), "DGS2"), "2y Treasury yield", "FRED DGS2", "%", "diff x100 (bp)", "0", "candidate")
    add("C6_cpi", monthly_series(fred("CPIAUCSL"), "CPIAUCSL"), "US CPI all items, SA", "FRED CPIAUCSL", "index", "100*dlog (m/m)", "1 month", "candidate")
    add("C7_vix", agg(fred("VIXCLS"), "VIXCLS"), "VIX", "FRED VIXCLS", "index", "100*dlog", "0", "candidate")
    add("C8_gepu", monthly_series(fred("GEPUCURRENT"), "GEPUCURRENT"), "Global economic policy uncertainty", "FRED GEPUCURRENT", "index", "100*dlog", "~1-3 months", "candidate")
    add("C9_gpr", monthly_series(pd.read_csv(f"{RAW}/gpr_monthly.csv"), "GPR", "month"), "Geopolitical risk index", "Caldara-Iacoviello", "index", "100*dlog", "~1 week", "candidate")
    add("C10_spx", agg(pd.read_csv(f"{RAW}/yahoo_sp500.csv"), "close"), "S&P 500", "Yahoo ^GSPC", "index", "100*dlog", "0", "candidate")
    add("C11_brent", agg(fred("DCOILBRENTEU"), "DCOILBRENTEU"), "Brent crude", "FRED DCOILBRENTEU", "US$/bbl", "100*dlog", "0", "candidate")
    tpu = pd.read_excel(f"{RAW}/tpu_raw.xlsx", sheet_name="TPU_MONTHLY")
    add("C12_tpu", pd.Series(tpu["TPU"].values, index=pd.to_datetime(tpu["DATE"]).dt.to_period("M")),
        "Trade policy uncertainty index", "Caldara-Iacoviello et al.", "index", "100*dlog", "~1 week", "candidate")

    # ---------------- Amendment 1: new candidates N1-N7 (N7 momentum is built from gold below)
    it = monthly_series(fred("IRLTLT01ITM156N"), "IRLTLT01ITM156N")
    de = monthly_series(fred("IRLTLT01DEM156N"), "IRLTLT01DEM156N")
    add("N1_it_de_spread", it - de, "Italy minus Germany 10y yield (OECD monthly avg)", "FRED IRLTLT01ITM156N - IRLTLT01DEM156N", "%", "diff x100 (bp)", "~1 month", "candidate")
    add("N2_fed_assets", agg(fred("WALCL"), "WALCL"), "Fed total assets (weekly)", "FRED WALCL", "US$ mn", "100*dlog", "1 day", "candidate")
    add("N3_stress", agg(fred("STLFSI4"), "STLFSI4"), "St. Louis Fed Financial Stress Index (weekly)", "FRED STLFSI4", "index (0 = normal)", "diff", "1 week", "candidate")
    add("N4_usd_em", agg(fred("DTWEXEMEGS"), "DTWEXEMEGS"), "US dollar vs emerging-market currencies", "FRED DTWEXEMEGS", "index", "100*dlog", "0", "candidate")
    add("N5_cny", agg(fred("DEXCHUS"), "DEXCHUS"), "Chinese yuan per US$", "FRED DEXCHUS", "CNY/US$", "100*dlog", "0", "candidate")
    add("N6a_de10", de, "Germany 10y government bond yield (OECD monthly avg)", "FRED IRLTLT01DEM156N", "%", "diff x100 (bp)", "~1 month", "candidate")
    add("N6b_jp10", monthly_series(fred("IRLTLT01JPM156N"), "IRLTLT01JPM156N"), "Japan 10y government bond yield (OECD monthly avg)", "FRED IRLTLT01JPM156N", "%", "diff x100 (bp)", "~1 month", "candidate")

    # ---------------- robustness
    add("R_gold_futures", monthly_last(pd.read_csv(f"{RAW}/yahoo_gold_futures.csv"), "close"), "COMEX gold front month, last close", "Yahoo GC=F", "US$/oz", "100*dlog", "0", "robustness")
    add("R_usepu", monthly_series(fred("USEPUINDXM"), "USEPUINDXM"), "US economic policy uncertainty", "FRED USEPUINDXM", "index", "100*dlog", "~1 month", "robustness")
    add("R_termprem", agg(fred("THREEFYTP10"), "THREEFYTP10"), "10y term premium (Kim-Wright)", "FRED THREEFYTP10", "%", "diff x100 (bp)", "0", "robustness")
    add("R_proxyrate", agg(pd.read_csv(f"{RAW}/manual_sf_proxy_funds_rate.csv"), "Proxy funds rate", "Date"), "SF Fed proxy funds rate", "SF Fed (manual)", "%", "diff x100 (bp)", "~1 week", "robustness")

    # ---------------- central bank buying (IMF IFS via WGC), Stage 2
    m = pd.read_excel(f"{RAW}/manual_wgc_central_banks.xlsx", sheet_name="Monthly", header=None)
    m = m.loc[:, m.iloc[0].notna()]
    cb = m.iloc[1:].set_index(0).iloc[:, 1:]
    cb.columns = pd.to_datetime(m.iloc[0, 2:].values).to_period("M")
    cb = cb.apply(pd.to_numeric, errors="coerce").drop(index=["Turkey*"], errors="ignore")   # official 'Turkey' only
    add("S_cb_tonnes", cb.sum(min_count=1), "Reported net central bank gold purchases", "WGC from IMF IFS (manual)", "tonnes", "level (flow)", "~2-4 months", "stage2")
    add("S_cb_reporters", cb.notna().sum(), "Countries reporting that month", "WGC from IMF IFS", "count", "none", "-", "quality flag")

    # ---------------- ETF holdings by region (WGC, month-end stocks)
    e = pd.read_excel(f"{RAW}/manual_wgc_etf_holdings.xlsx", sheet_name="Holdings by month", header=None)
    region = e.iloc[3, 5:]
    body = e.iloc[6:]
    body = body[pd.to_datetime(body[0], errors="coerce").notna()]
    when = pd.to_datetime(body[0]).dt.to_period("M")
    funds = body.iloc[:, 5:].apply(pd.to_numeric, errors="coerce"); funds.columns = region.values
    reg = funds.T.groupby(level=0).sum(min_count=1).T; reg.index = when
    tot = pd.to_numeric(body[3], errors="coerce"); tot.index = when
    add("S_etf_total_t", tot, "Global gold ETF holdings, month end", "WGC (manual)", "tonnes", "diff (flow)", "~1 week", "stage2/6")
    for r in ["North America", "Europe", "Asia", "Other"]:
        add(f"S_etf_{r.split()[0].lower()}_t", reg[r], f"Gold ETF holdings, {r}", "WGC (manual)", "tonnes", "diff (flow)", "~1 week", "stage2/6")

    # ---------------- positioning and Stage 6 predictors
    cot = pd.read_csv(f"{RAW}/cftc_cot_gold_weekly.csv")
    cot["mm_net_pct_oi"] = 100 * (cot["M_Money_Positions_Long_All"] - cot["M_Money_Positions_Short_All"]) / cot["Open_Interest_All"]
    add("P_mm_net_pct_oi", agg(cot, "mm_net_pct_oi"), "CFTC managed-money net long, % of open interest", "CFTC COT disaggregated", "%", "level; change = X3", "3 days", "stage6 / circular")
    add("P_gvz", agg(fred("GVZCLS"), "GVZCLS"), "Gold implied volatility (GVZ)", "FRED GVZCLS", "index", "level, lagged", "0", "stage6")
    add("P_curve", agg(fred("T10Y2Y"), "T10Y2Y"), "10y minus 2y Treasury spread", "FRED T10Y2Y", "%", "level, lagged", "0", "stage6")

    # ---------------- India (Stage 4; RBI price exists only as monthly averages)
    add("I_usdinr", agg(fred("DEXINUS"), "DEXINUS"), "INR per USD", "FRED DEXINUS", "INR/US$", "100*dlog", "0", "stage4")
    rbi = pd.read_csv(f"{RAW}/rbi_mumbai_london.csv")
    add("I_mumbai", monthly_series(rbi, "mumbai_inr_10g", "month"), "Mumbai gold, monthly average", "RBI Handbook Table 163", "INR/10g", "100*dlog", "~1 year", "stage4")

    # ---------------- Amendment 2: proxies for exception-month causes (N8, N11 built from daily data)
    agg_noisy = monthly_mean if design == "avg" else last5_mean
    fut = pd.read_csv(f"{RAW}/yahoo_gold_futures.csv", parse_dates=["date"]).set_index("date")["close"]
    gld = pd.read_csv(f"{RAW}/yahoo_gld.csv", parse_dates=["date"]).set_index("date")["close"]
    cp = pd.read_excel(f"{RAW}/manual_wgc_local_premiums.xlsx", sheet_name="Chinese premiums-discounts", header=None).iloc[5:, :2]
    cp.columns = ["date", "prem_usd"]
    cp["date"] = pd.to_datetime(cp["date"], errors="coerce"); cp = cp.dropna().set_index("date")
    cp["px"] = fut.reindex(cp.index).ffill()
    cp["prem_pct"] = 100 * pd.to_numeric(cp["prem_usd"], errors="coerce") / cp["px"]
    add("N8_china_prem", agg_noisy(cp.reset_index(), "prem_pct"), "China local gold premium, % of gold price",
        "WGC local premiums (manual); price = COMEX GC=F", "% of price", "level", "~1 week", "candidate")
    ip = pd.read_excel(f"{RAW}/manual_wgc_local_premiums.xlsx", sheet_name="Indian premiums-discounts", header=None).iloc[5:, :2]
    ip.columns = ["date", "prem_usd"]
    ip["date"] = pd.to_datetime(ip["date"], errors="coerce"); ip = ip.dropna().set_index("date")
    ip["prem_pct"] = 100 * pd.to_numeric(ip["prem_usd"], errors="coerce") / fut.reindex(ip.index).ffill()
    add("D_india_prem", agg_noisy(ip.reset_index(), "prem_pct"), "India local gold premium/discount, % of gold price (from 2012)",
        "WGC local premiums (manual)", "% of price", "level", "~1 week", "descriptive")
    basis = (100 * np.log(fut / gld.reindex(fut.index))).dropna()
    basis = (basis - basis.rolling(250, min_periods=60).median()).dropna().rename("basis").reset_index()
    add("N11_fut_premium", agg_noisy(basis, "basis"), "COMEX futures over GLD, vs trailing 250-day median",
        "Yahoo GC=F and GLD", "%", "level", "0", "candidate")

    lv = pd.DataFrame(L)

    # ---------------- transformations
    T = pd.DataFrame(index=idx)
    T["gold_ret"] = dlog(lv["gold"])
    for c in ["C3_usd", "C6_cpi", "C7_vix", "C8_gepu", "C9_gpr", "C10_spx", "C11_brent", "C12_tpu",
              "N2_fed_assets", "N4_usd_em", "N5_cny", "R_gold_futures", "R_usepu", "I_usdinr", "I_mumbai"]:
        T[c] = dlog(lv[c])
    for c in ["C1_real10", "C2_bei10", "C4_fedfunds", "C5_y2", "N1_it_de_spread", "N6a_de10", "N6b_jp10",
              "R_termprem", "R_proxyrate"]:
        T[c] = dbp(lv[c])
    T["N3_stress"] = lv["N3_stress"].diff()
    T["N7_momentum3"] = T["gold_ret"].shift(1) + T["gold_ret"].shift(2) + T["gold_ret"].shift(3)   # known before month t
    # Amendment 2 transformations
    T["N8_china_prem"] = lv["N8_china_prem"]
    T["N9_china_prem_chg"] = lv["N8_china_prem"].diff()
    gfull = monthly_series(pd.read_csv(f"{RAW}/gpr_monthly.csv"), "GPR", "month").sort_index()   # full history, so 2010 has a trailing year
    T["N10_gpr_shock"] = (100 * np.log(gfull / gfull.shift(1).rolling(12, min_periods=12).mean())).reindex(idx)
    T["N11_fut_premium"] = lv["N11_fut_premium"]
    T["N12_termprem"] = dbp(lv["R_termprem"])
    T["D_india_prem"] = lv["D_india_prem"]
    # circular block
    T["X1_etf_west_flow_t"] = lv["S_etf_north_t"].diff() + lv["S_etf_europe_t"].diff()
    T["X2_etf_asia_flow_t"] = lv["S_etf_asia_t"].diff()
    T["X3_cftc_change"] = lv["P_mm_net_pct_oi"].diff()
    # stage 2 and 6 series
    T["S_cb_tonnes"] = lv["S_cb_tonnes"]
    T["S_cb_reporters"] = lv["S_cb_reporters"]
    for c in [c for c in lv if c.startswith("S_etf_")]:
        T[c[:-2] + "_flow_t"] = lv[c].diff()
    for c in ["P_mm_net_pct_oi", "P_gvz", "P_curve"]:
        T[c] = lv[c]

    # ---------------- flags
    T["F_zero_rate"] = (lv["C4_fedfunds"] < 0.25).astype(int)
    T["F_train"] = ((T.index >= pd.Period("2010-01", "M")) & (T.index <= pd.Period("2019-12", "M"))).astype(int)
    cbz = (T["S_cb_tonnes"] - T["S_cb_tonnes"].median()) / (T["S_cb_tonnes"].quantile(.75) - T["S_cb_tonnes"].quantile(.25))
    T["F_cb_lumpy"] = (cbz.abs() > 5).astype(int)
    trail = T["S_cb_reporters"].rolling(12, min_periods=6).median().shift(1)
    T["F_cb_incomplete"] = ((T["S_cb_reporters"] < 0.85 * trail) | T["S_cb_reporters"].isna()).astype(int)

    T["N13_cb_tonnes"] = T["S_cb_tonnes"].where((T["F_cb_lumpy"] == 0) & (T["F_cb_incomplete"] == 0))
    T, lv = T.loc["2010-01":], lv.loc["2010-01":]
    T.index.name = lv.index.name = "month"
    out = lv.add_prefix("lvl_").join(T)
    return out, D


if __name__ == "__main__":
    dicts = []
    for design, fname in [("avg", "gold_monthly.csv"), ("end", "gold_monthend.csv")]:
        out, D = build(design)
        out.to_csv(f"{OUT}/{fname}")
        dicts += D
        print(f"{design}: rows {len(out)}, cols {out.shape[1]}, {out.index.min()} to {out.index.max()}, "
              f"gold_ret non-missing {out.gold_ret.notna().sum()}")
    pd.DataFrame(dicts).to_csv(f"{OUT}/data_dictionary.csv", index=False)
