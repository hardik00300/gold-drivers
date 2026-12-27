"""
get_data.py: download every raw series for the gold drivers project.

HOW TO RUN (Windows, once):
    pip install pandas requests yfinance xlrd openpyxl
    python get_data.py

What it does:
    - Downloads each series into data/raw/ as CSV (or the original Excel file).
    - Writes data/raw/_download_log.csv with status, rows, first and last date.
    - Zips data/raw into gold_raw_data.zip so you can upload one file.
Each source is independent: if one fails, the rest still download.
Nothing is transformed here; all cleaning happens in Stage 0 build.

Some files must be downloaded by hand first: see data/README.md.
"""

import io
import os
import shutil
import zipfile
from datetime import date, datetime

import pandas as pd
import requests

START = "2009-11-01"           # one extra month so Dec-2009 returns can be computed
RAW = os.path.join("data", "raw")
os.makedirs(RAW, exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (research script; gold drivers project)"}
log = []


def record(name, source, df=None, date_col=None, status="ok", note=""):
    row = {"name": name, "source": source, "status": status, "rows": None,
           "first": None, "last": None, "note": note,
           "downloaded": datetime.now().strftime("%Y-%m-%d %H:%M")}
    if df is not None and status == "ok":
        row["rows"] = len(df)
        if date_col is not None and len(df):
            d = pd.to_datetime(df[date_col], errors="coerce")
            row["first"], row["last"] = str(d.min().date()), str(d.max().date())
    log.append(row)
    print(f"[{status:6s}] {name:28s} {row['rows'] or '':>6} rows  {row['first'] or ''} .. {row['last'] or ''}  {note}")


def get(url, **kw):
    r = requests.get(url, headers=HEADERS, timeout=60, **kw)
    r.raise_for_status()
    return r


# ---------------------------------------------------------------- Tidy the hand-downloaded World Gold Council files
def tidy_manual_files():
    """Fixes names saved as .xlsx.xlsx (the older file goes to previous_versions) and the Dec 2026 change in the
    central bank layout (extra helper rows and a lookup column above and beside the country table)."""
    from datetime import datetime
    old = os.path.join(RAW, "previous_versions"); os.makedirs(old, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for f in sorted(os.listdir(RAW)):
        if f.startswith("manual_") and f.endswith(".xlsx.xlsx"):
            good = f[:-5]
            if os.path.exists(os.path.join(RAW, good)):
                os.replace(os.path.join(RAW, good), os.path.join(old, f"{good[:-5]}_until_{stamp}.xlsx"))
            os.replace(os.path.join(RAW, f), os.path.join(RAW, good)); print(f"  renamed {f} to {good}")
    cb = os.path.join(RAW, "manual_wgc_central_banks.xlsx")
    if os.path.exists(cb):
        x = pd.read_excel(cb, sheet_name="Monthly", header=None)
        if str(x.iloc[0, 0]) != "Country":
            row = next(i for i in range(20) if str(x.iloc[i, 1]) == "Country")
            t = x.iloc[row:, 1:]; t = t.loc[:, t.iloc[0].notna()]; t = t[t.iloc[:, 0].notna()]
            os.replace(cb, os.path.join(old, f"manual_wgc_central_banks_original_{stamp}.xlsx"))
            t.to_excel(cb, sheet_name="Monthly", header=False, index=False); print("  central bank file: new layout converted")


try:
    tidy_manual_files()
except Exception as e:
    print(f"  Could not tidy the manual files ({e}). If one is open in Excel, close it and run again.")

# ---------------------------------------------------------------- FRED (no API key needed)
FRED = {
    "DFII10": "C1 10y real yield (TIPS), %",
    "T10YIE": "C2 10y breakeven inflation, %",
    "DTWEXBGS": "C3 broad trade-weighted dollar index",
    "FEDFUNDS": "C4 effective fed funds rate, %",
    "DGS2": "C5 2-year Treasury yield, %",
    "CPIAUCSL": "C6 CPI all items, SA index",
    "VIXCLS": "C7 VIX close",
    "GEPUCURRENT": "C8 global economic policy uncertainty",
    "DCOILBRENTEU": "C11 Brent crude, $/bbl",
    "USEPUINDXM": "robustness: US economic policy uncertainty",
    "GVZCLS": "Stage 6: gold implied volatility (GVZ)",
    "T10Y2Y": "Stage 6: 10y minus 2y Treasury spread, %",
    "THREEFYTP10": "robustness: 10y term premium (Kim-Wright)",
    "DEXINUS": "Stage 4: INR per USD, daily",
    # added 29 Nov 2026 after the 2010-19 literature review
    "IRLTLT01ITM156N": "N1 Italy 10y government bond yield, monthly avg (OECD)",
    "IRLTLT01DEM156N": "N1/N6 Germany 10y government bond yield, monthly avg (OECD)",
    "IRLTLT01JPM156N": "N6 Japan 10y government bond yield, monthly avg (OECD)",
    "WALCL": "N2 Fed total assets, weekly (Wednesday)",
    "STLFSI4": "N3 St. Louis Fed Financial Stress Index, weekly",
    "DTWEXEMEGS": "N4 US dollar vs emerging-market currencies, daily",
    "DEXCHUS": "N5 Chinese yuan per USD, daily",
}
for sid, desc in FRED.items():
    try:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={START}"
        df = pd.read_csv(io.StringIO(get(url).text))
        df.columns = ["date", sid]
        df[sid] = pd.to_numeric(df[sid], errors="coerce")   # FRED uses "." for missing
        df.to_csv(os.path.join(RAW, f"fred_{sid}.csv"), index=False)
        record(f"fred_{sid}", f"FRED {sid}: {desc}", df, "date")
    except Exception as e:
        record(f"fred_{sid}", f"FRED {sid}: {desc}", status="FAILED", note=str(e)[:120])

# Stage 7 (Amendment 7): long history of key factors from 2000, separate files (fred_<id>_long.csv)
FRED_LONG = {"DFII10": "10y real yield (from 2003)", "DTWEXBGS": "broad dollar, new (from 2006)",
             "DTWEXB": "broad dollar, old (1995-2019), to extend the dollar before 2006",
             "VIXCLS": "VIX", "DGS2": "2y yield", "T10YIE": "10y breakeven (from 2003)",
             "GVZCLS": "gold volatility index (from 2008)", "STLFSI4": "financial stress index (weekly)",
             # Amendment 9: Fed policy and inflation factors for the crash fingerprint
             "FEDFUNDS": "effective fed funds rate (monthly)", "DFF": "effective fed funds rate (daily)",
             "CPIAUCSL": "CPI, all items (monthly)"}
for sid, desc in FRED_LONG.items():
    try:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=2000-01-01"
        df = pd.read_csv(io.StringIO(get(url).text))
        df.columns = ["date", sid]
        df[sid] = pd.to_numeric(df[sid], errors="coerce")
        df.to_csv(os.path.join(RAW, f"fred_{sid}_long.csv"), index=False)
        record(f"fred_{sid}_long", f"FRED {sid} from 2000: {desc}", df, "date")
    except Exception as e:
        record(f"fred_{sid}_long", f"FRED {sid} from 2000: {desc}", status="FAILED", note=str(e)[:120])

# ---------------------------------------------------------------- Gold price (World Bank Pink Sheet, monthly avg)
try:
    url = "https://raw.githubusercontent.com/datasets/gold-prices/main/data/monthly.csv"
    df = pd.read_csv(io.StringIO(get(url).text))
    df.to_csv(os.path.join(RAW, "wb_gold_monthly.csv"), index=False)
    record("wb_gold_monthly", "World Bank Pink Sheet gold $/oz (via datasets/gold-prices)", df, df.columns[0])
except Exception as e:
    record("wb_gold_monthly", "World Bank Pink Sheet gold", status="FAILED", note=str(e)[:120])

# ---------------------------------------------------------------- Yahoo: S&P 500 and COMEX gold futures (daily)
try:
    import yfinance as yf
    for tic, name, desc, start in [("^GSPC", "yahoo_sp500", "C10 S&P 500 close", START),
                                   ("GC=F", "yahoo_gold_futures", "robustness: COMEX gold front-month close", START),
                                   ("GLD", "yahoo_gld", "month-end design: SPDR Gold Shares close (tracks LBMA price, 0.40%/yr fee)", START),
                                   # Stage 6 (Amendment 5): long history for the support/resistance test, separate files
                                   ("GC=F", "yahoo_gold_futures_long", "Stage 6: COMEX gold front-month close from 2000", "2000-01-01"),
                                   ("GLD", "yahoo_gld_long", "Stage 6: GLD close from launch (Nov 2004)", "2000-01-01"),
                                   ("ACWI", "yahoo_acwi_long", "write-up chart: iShares MSCI ACWI ETF close (from Mar 2008)", "2008-01-01")]:
        try:
            df = yf.download(tic, start=start, progress=False, auto_adjust=False)
            if df is None or df.empty:
                raise ValueError("empty result (Yahoo blocked or ticker changed)")
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.reset_index()[["Date", "Close"]].rename(columns={"Date": "date", "Close": "close"})
            if df.empty:
                raise ValueError("empty result")
            df.to_csv(os.path.join(RAW, f"{name}.csv"), index=False)
            record(name, f"Yahoo {tic}: {desc}", df, "date")
        except Exception as e:
            record(name, f"Yahoo {tic}: {desc}", status="FAILED", note=str(e)[:120])
except ImportError:
    record("yahoo", "Yahoo Finance", status="FAILED", note="pip install yfinance")

# ---------------------------------------------------------------- Geopolitical risk index (Caldara & Iacoviello)
try:
    url = "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls"
    content = get(url).content
    with open(os.path.join(RAW, "gpr_data_export.xls"), "wb") as f:
        f.write(content)
    df = pd.read_excel(io.BytesIO(content))
    keep = [c for c in df.columns if str(c).lower() in ("month", "gpr", "gprt", "gpra")]
    df[keep].to_csv(os.path.join(RAW, "gpr_monthly.csv"), index=False)
    record("gpr_monthly", "C9 Caldara-Iacoviello GPR index", df[keep], keep[0] if keep else None)
except Exception as e:
    record("gpr_monthly", "C9 Caldara-Iacoviello GPR index", status="FAILED", note=str(e)[:120])

# ---------------------------------------------------------------- Trade policy uncertainty (Caldara-Iacoviello et al.)
tpu_ok = False
for url in ["https://www.matteoiacoviello.com/tpu_files/tpu_web_latest.xlsx",
            "https://www.matteoiacoviello.com/tpu_files/tpu_web_latest.xls"]:
    try:
        content = get(url).content
        ext = url.rsplit(".", 1)[1]
        with open(os.path.join(RAW, f"tpu_raw.{ext}"), "wb") as f:
            f.write(content)
        record("tpu_raw", "C12 trade policy uncertainty index (raw Excel)", pd.DataFrame({"bytes": [len(content)]}),
               note="parsed in Stage 0 build")
        tpu_ok = True
        break
    except Exception:
        continue
if not tpu_ok:
    record("tpu_raw", "C12 trade policy uncertainty index", status="FAILED",
           note="download manually from matteoiacoviello.com/tpu.htm ('aggregate TPU data'), save as data/raw/manual_tpu.xlsx")

# ---------------------------------------------------------------- CFTC disaggregated COT, COMEX gold (weekly)
GOLD_NAME = "GOLD - COMMODITY EXCHANGE INC."
cot_frames = []
cot_files = ["fut_disagg_txt_hist_2006_2016.zip"] + [f"fut_disagg_txt_{y}.zip" for y in range(2017, date.today().year + 1)]
for fn in cot_files:
    try:
        z = zipfile.ZipFile(io.BytesIO(get(f"https://www.cftc.gov/files/dea/history/{fn}").content))
        for member in z.namelist():
            raw = pd.read_csv(z.open(member), low_memory=False)
            g = raw[raw["Market_and_Exchange_Names"].str.strip() == GOLD_NAME]
            cot_frames.append(g)
    except Exception as e:
        record(f"cftc_{fn}", "CFTC disaggregated COT", status="FAILED", note=str(e)[:120])
if cot_frames:
    cot = pd.concat(cot_frames, ignore_index=True)
    date_col = [c for c in cot.columns if "YYYY-MM-DD" in c][0]
    cols = [date_col, "Open_Interest_All", "M_Money_Positions_Long_All", "M_Money_Positions_Short_All",
            "Prod_Merc_Positions_Long_All", "Prod_Merc_Positions_Short_All"]
    cot = cot[[c for c in cols if c in cot.columns]].rename(columns={date_col: "date"})
    cot = cot.drop_duplicates("date").sort_values("date")
    cot.to_csv(os.path.join(RAW, "cftc_cot_gold_weekly.csv"), index=False)
    record("cftc_cot_gold_weekly", "Stage 6: CFTC COT COMEX gold, managed money", cot, "date")

# ---------------------------------------------------------------- SPDR GLD holdings (daily)
try:
    url = "https://www.spdrgoldshares.com/assets/dynamic/GLD/GLD_US_archive_EN.csv"
    text = get(url).text
    with open(os.path.join(RAW, "spdr_gld_archive_raw.csv"), "w", encoding="utf-8") as f:
        f.write(text)
    record("spdr_gld_archive_raw", "Stage 6: SPDR GLD holdings (tonnes), raw file", pd.DataFrame({"x": text.splitlines()}),
           note="raw text saved; parsed in Stage 0 build")
except Exception as e:
    record("spdr_gld_archive_raw", "Stage 6: SPDR GLD holdings", status="FAILED",
           note="download manually from spdrgoldshares.com > GLD > Historical archive; " + str(e)[:60])

# ---------------------------------------------------------------- Manual file check
for fn, desc in [("manual_wgc_central_banks.xlsx", "WGC central bank net purchases, quarterly"),
                 ("manual_wgc_etf_holdings.xlsx", "WGC gold ETF holdings by region, monthly"),
                 ("manual_sf_proxy_funds_rate.csv", "SF Fed proxy funds rate (robustness)")]:
    path = os.path.join(RAW, fn)
    record(fn.replace(".xlsx", "").replace(".csv", ""), desc,
           status="ok" if os.path.exists(path) else "MISSING",
           note="" if os.path.exists(path) else "download by hand and save in data/raw with this name")

# ---------------------------------------------------------------- Log and zip
pd.DataFrame(log).to_csv(os.path.join(RAW, "_download_log.csv"), index=False)
shutil.make_archive("gold_raw_data", "zip", RAW)
failed = [r["name"] for r in log if r["status"] != "ok"]
print("\nDone.")
print("Not downloaded:", ", ".join(failed) if failed else "none")
