# Data

`python get_data.py` downloads the automatic series (FRED, World Bank gold price, Yahoo Finance, CFTC, geopolitical and trade policy uncertainty indices).

These need a manual download. They are not included here because their owners limit redistribution. Save them in `data/raw/` with these names:

| File | Source |
|---|---|
| manual_wgc_central_banks.xlsx | World Gold Council, gold.org: central bank holdings and changes (free sign-up) |
| manual_wgc_etf_holdings.xlsx | World Gold Council: gold ETF holdings and flows |
| manual_wgc_supply_demand.xlsx | World Gold Council, Gold Demand Trends: supply and demand tables (data by Metals Focus) |
| manual_wgc_local_premiums.xlsx | World Gold Council: local gold price premiums |
| manual_sf_proxy_funds_rate.csv | San Francisco Fed: proxy funds rate |
| rbi_mumbai_london.csv | Reserve Bank of India, Handbook of Statistics: gold price in Mumbai and London |

Included: `manual_event_dates.csv` (Fed meeting and US inflation release dates) and `manual_india_gold_duty.csv` (India's gold import duty changes), both compiled from public announcements.
