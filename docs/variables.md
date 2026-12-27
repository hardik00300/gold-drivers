# Variable documentation

Project: What drives monthly gold returns, 2010 to present
Status: Stage 0 (pre-registration). Written before any model results were seen.
Last updated: 24 Nov 2026 (kept as written; later variables are in preregistration.md, sections 12-24)

Note on stage numbers: this file uses the first plan (Stage 3 regimes, Stage 4 India, Stage 5 robustness). In the final study these became Stage 2, Stage 11 and the month-end checks inside each stage. See docs/study_map.md.

## 1. How variables were chosen

A variable enters the candidate pool only if it passes all three filters:

1. **Economic channel.** It must connect to one of the ways gold is priced:
   - **Opportunity cost:** gold pays no interest and costs money to store, so it competes with interest-bearing assets (O'Callaghan, IMF WP/91/120).
   - **Currency:** gold is priced in US dollars.
   - **Inflation hedge:** gold is held to preserve purchasing power.
   - **Fear and uncertainty:** gold is bought as a safe asset in stress.
   - **Who is buying:** official-sector and investor flows (O'Callaghan; WGC).
   - **Market positioning:** leveraged paper trading moves prices (O'Callaghan, sections on futures and leverage contracts).
2. **Literature basis.** It is used or argued for in at least one published study or institutional report (sources listed per variable).
3. **Data.** Free, public, at least monthly, back to December 2009.

The selection rule that decides which candidates survive is fixed in the pre-registration note, not here. Every candidate, including rejected ones, stays logged in this file.

## 2. Stage 1 candidate pool (12 variables)

All series are converted to monthly averages to match the gold price, which is a monthly average.

### C1. 10-year real yield (TIPS)
- **Series:** FRED `DFII10`, daily. Monthly change in basis points.
- **Channel:** opportunity cost.
- **Expected sign:** negative.
- **Why:** the real yield is the return given up by holding gold instead of a safe, inflation-protected bond. When it rises, holding gold costs more.
- **Basis:**
  - Barsky and Summers (1988), *Gibson's Paradox and the Gold Standard*: gold's real price moves inversely with long-term real rates. [NBER WP 1680](https://www.nber.org/system/files/working_papers/w1680/w1680.pdf)
  - Chicago Fed Letter No. 464 (2021), *What Drives Gold Prices?*: the negative real-rate effect holds across frequencies. [Link](https://www.chicagofed.org/publications/chicago-fed-letter/2021/464)
  - University of Malta, *An Analysis of the Relationship Between Real Yields and Gold*: the link weakened after COVID. This is the motivation for H2. [Link](https://www.um.edu.mt/library/oar/bitstream/123456789/140667/1/2518EMABFI533005056469_1.pdf)
  - Janus Henderson (Jun 2026), *Chart to Watch*: real yields set direction, central banks set the floor (commentary). [Link](https://www.janushenderson.com/hub/article/chart-to-watch-whats-behind-the-divergence-between-gold-and-real-treasury-yields/)
- **Caveat:** none expected beyond the H2 instability.

### C2. 10-year breakeven inflation
- **Series:** FRED `T10YIE`, daily. Monthly change in basis points.
- **Channel:** inflation hedge (expected inflation).
- **Expected sign:** positive.
- **Why:** it is the market's expected inflation rate. It tests whether investors buy gold when they expect more inflation. Together with C1 it splits the nominal yield into a real-return part and an inflation part, which gold may react to differently.
- **Basis:**
  - Econofact gold price regression note (2025): monthly model with real long-term rates, inflation expectations and global uncertainty. [Link](https://econofact.org/wp-content/uploads/2025/03/Gold-price-regression-result.pdf)
  - Chicago Fed Letter No. 464 (2021): includes inflation alongside real rates.
- **Caveat:** may overlap with Brent (C11); checked by VIF.

### C3. Broad trade-weighted US dollar
- **Series:** FRED `DTWEXBGS`, daily. Monthly log return.
- **Channel:** currency.
- **Expected sign:** negative.
- **Why:** gold is priced in dollars. A weaker dollar makes gold cheaper in other currencies, raising demand and the dollar price. The broad index is used instead of DXY because DXY is about 58% euro and underweights Asian currencies, where most physical demand sits (our sanity checks: India alone holds about 14% of above-ground gold).
- **Basis:**
  - Sjaastad and Scacciavillani (1996), *The Price of Gold and the Exchange Rate*, Journal of International Money and Finance.
  - Capie, Mills and Wood (2005), *Gold as a Hedge Against the Dollar*, Journal of International Financial Markets, Institutions and Money.
  - *The analysis of factors affecting global gold price* (Resources Policy, 2019): uses the dollar index among its factors. [Link](https://www.sciencedirect.com/science/article/abs/pii/S0301420719304337)
- **Caveat:** none.

### C4. Federal funds rate (actual policy)
- **Series:** FRED `FEDFUNDS`, monthly. Monthly change in basis points.
- **Channel:** opportunity cost (actual policy decisions).
- **Expected sign:** negative.
- **Why:** measures what the Fed actually did. Kept unchanged even though it is near zero for about 97 of the ~202 sample months (Dec 2008 – Dec 2015, Mar 2020 – Mar 2022): its effect is estimated from the ~105 months when it moved, and the flat months are studied on purpose (see the zero-rate split test below).
- **Basis:** *The analysis of factors affecting global gold price* (Resources Policy, 2019) includes the federal funds rate.
- **Caveat:** data is complete and consistent; the issue is lack of movement at zero rates, when policy worked through QE and guidance instead.
- **Zero-rate split test (Stage 2):** compare model fit in zero-rate vs rate-moving months, and list the largest gold moves that happened while the fed funds rate was flat (e.g. 2013) with what moved instead.

### C5. 2-year Treasury yield (expected policy)
- **Series:** FRED `DGS2`, daily. Monthly change in basis points.
- **Channel:** opportunity cost (expected policy path, forward guidance).
- **Expected sign:** negative.
- **Why:** the market's expectation of Fed policy over the next two years. It moves when guidance or QE signals change, including when the fed funds rate is stuck at zero. It answers a different question from C4 (expected vs actual policy).
- **Basis:** Hanson and Stein (2015), *Monetary policy and long-term real rates*, Journal of Financial Economics: uses changes in the 2-year yield as the measure of monetary policy news.
- **Caveat:** overlaps partly with C1 and C4; checked by VIF.
- **Considered and rejected as a replacement:** SF Fed Proxy Funds Rate. It is built from 12 market variables including Treasury yields and spreads, so it double-counts C1/C2, and it diverges from the actual rate (above 5¼% vs 3–3¼% in Sep 2022). Kept as a robustness check only. [SF Fed Economic Letter, Nov 2022](https://www.frbsf.org/publications/economic-letter/2022/november/monetary-policy-stance-is-tighter-than-federal-funds-rate/)

### C6. US CPI inflation (realised)
- **Series:** FRED `CPIAUCSL`, monthly. Month-on-month log change.
- **Channel:** inflation hedge (realised inflation).
- **Expected sign:** positive.
- **Why:** tests the popular claim that gold tracks actual inflation, separately from expected inflation (C2).
- **Basis:**
  - Ghosh, Levin, Macmillan and Wright (2004), *Gold as an Inflation Hedge?*, Studies in Nonlinear Dynamics and Econometrics.
  - *The analysis of factors affecting global gold price* (2019) includes CPI.
  - Erb and Harvey (2013), *The Golden Dilemma*, Financial Analysts Journal: questions the short-run inflation-hedge claim.
- **Caveat:** CPI is released mid-following-month. Fine for the explanatory model; for Stage 6 it must be lagged.

### C7. VIX
- **Series:** FRED `VIXCLS`, daily. Monthly log change.
- **Channel:** fear (financial-market stress).
- **Expected sign:** positive.
- **Why:** tests gold's safe-haven role during equity-market stress.
- **Basis:** Baur and Lucey (2010), *Is Gold a Hedge or a Safe Haven?*, Financial Review.
- **Caveat:** the sign can flip in a liquidity crunch (March 2020: gold sold to raise cash). Correlated with C10; checked by VIF.

### C8. Global economic policy uncertainty
- **Series:** FRED `GEPUCURRENT` (Davis, current-price GDP weights), monthly. Monthly log change.
- **Channel:** uncertainty (policy and economic).
- **Expected sign:** positive.
- **Why:** captures political and policy uncertainty that equity volatility misses. Global rather than US because gold is a global market.
- **Basis:**
  - Econofact note (2025) uses a global uncertainty index.
  - Davis (2016), *An Index of Global Economic Policy Uncertainty*, NBER WP 22740. [Link](https://www.nber.org/papers/w22740)
- **Caveat:** none.

### C9. Geopolitical risk index (GPR)
- **Series:** Caldara–Iacoviello GPR, monthly. Monthly log change.
- **Channel:** fear (war and geopolitical tension).
- **Expected sign:** positive.
- **Why:** after the 2022 freezing of Russia's reserves, central banks cite geopolitical risk as a reason to hold gold. This is directly relevant to the post-2022 break we expect to find (H2).
- **Basis:**
  - Caldara and Iacoviello (2022), *Measuring Geopolitical Risk*, American Economic Review 112(4). [Link](https://www.aeaweb.org/doi/10.1257/aer.20191823)
  - Baur and Smales (2020), *Hedging geopolitical risk with precious metals*, Journal of Banking and Finance 117. [Link](https://ideas.repec.org/a/eee/jbfina/v117y2020ics037842662030090x.html)
  - WGC Central Bank Gold Reserves Survey 2025, *Strategic considerations in reserves management*. [Link](https://www.gold.org/goldhub/research/central-bank-gold-reserves-survey-2025/strategic-considerations-in-reserves-management)
- **Caveat:** none.

### C10. S&P 500
- **Series:** Yahoo `^GSPC`, daily close. Monthly log return.
- **Channel:** competing asset / safe haven.
- **Expected sign:** negative or zero.
- **Why:** tests whether gold moves against equities (hedge) or with them (risk asset).
- **Basis:**
  - Baur and Lucey (2010).
  - *The analysis of factors affecting global gold price* (2019) includes the S&P 500.
- **Caveat:** correlated with C7; checked by VIF.

### C11. Brent crude oil
- **Series:** FRED `DCOILBRENTEU`, daily. Monthly log return.
- **Channel:** inflation and broad commodity co-movement.
- **Expected sign:** positive.
- **Why:** oil feeds inflation and moves with the commodity cycle.
- **Basis:** *The analysis of factors affecting global gold price* (2019) includes oil.
- **Caveat:** overlaps with C2; checked by VIF.

### C12. Trade policy uncertainty (TPU)
- **Series:** Caldara–Iacoviello et al. TPU index, monthly. Monthly log change.
- **Channel:** uncertainty (US trade policy: tariffs, trade wars).
- **Expected sign:** positive.
- **Why:** US administration tariff policy (2018–19 trade war, 2025 tariffs) is a distinct source of uncertainty not isolated by C8 or C9.
- **Basis:**
  - Caldara, Iacoviello, Molligo, Prestipino and Raffo (2020), *The economic effects of trade policy uncertainty*, Journal of Monetary Economics. [Index page](https://www.matteoiacoviello.com/tpu.htm)
  - Uncertainty channel for gold: Econofact (2025); Baur and Lucey (2010).
- **Caveat:** no study found that tests TPU and gold directly; included on the strength of the uncertainty channel and the in-sample tariff episodes. Overlaps partly with C8.

## 2b. Stage 2 dedicated tests
- **Zero-rate split** (see C4).
- **ETF flows: lead or follow?** Same-month ETF buying is part of the price move, so it is not a Stage 1 driver. Instead: Granger causality in both directions between monthly ETF flows and gold returns, before and after the estimated breaks. Motivation: in 2023 global gold ETFs had ~US$15bn of outflows (third straight year) while gold rose 15% and central banks bought heavily (WGC via [Kitco](https://www.kitco.com/news/article/2024-01-09/gold-etf-outflows-continued-december-2023-was-third-straight-year-net)); by Q3 2026 holdings hit a record 4,256t ([WGC](https://www.gold.org/goldhub/research/gold-demand-trends/gold-demand-trends-q3-2026/investment)). Data: WGC monthly ETF holdings by region (manual download), SPDR GLD as backup.

## 3. Variables used outside the Stage 1 pool

| Variable | Series | Role | Why not in the Stage 1 pool |
|---|---|---|---|
| Gold price (main) | World Bank Pink Sheet, monthly average (LBMA-based), via `datasets/gold-prices` mirror | Dependent variable | — |
| Gold, month-end | Yahoo `GC=F` | Stage 5 robustness | A check on the main series, not a driver |
| Central bank gold buying | WGC quarterly (manual download) | Stage 2–3 regime definition | Quarterly only; interpolating to monthly would invent information |
| US policy uncertainty | FRED `USEPUINDXM` | Stage 5 robustness | Duplicates C8 |
| ETF holdings | WGC monthly by region (manual); SPDR GLD backup | Stage 2 lead/lag test; Stage 6 lagged | Same-month ETF buying is gold demand itself (reverse causality) |
| SF Fed Proxy Funds Rate | SF Fed (manual download) | Stage 5 robustness | Built from Treasury yields and spreads; double-counts C1/C2 |
| 10-year term premium | FRED `THREEFYTP10` (Kim–Wright) | Stage 5 robustness | Part of the 10y yield (overlaps C1); gold link rests on 2025–26 commentary only |
| CFTC managed-money net position | CFTC Commitments of Traders, disaggregated | Stage 6, lagged | Positioning predictor; O'Callaghan on leveraged paper trading |
| Gold implied volatility | FRED `GVZCLS` | Stage 6, lagged | Forecasting/range variable |
| Yield curve 10y–2y | FRED `T10Y2Y` | Stage 6, lagged | Expectations predictor |
| Momentum (1/3/6/12m) | Derived from gold price | Stage 6 | Forecasting variable |
| Mumbai gold price | RBI Handbook, Table 163 | Stage 4 | India equation |
| USD/INR | FRED `DEXINUS` | Stage 4 | India equation |
| Import duty | WGC notes | Stage 4 | India equation; pass-through ≈ 0.95 in sanity checks |
| Festive months, 2013–14 import curbs | Calendar | Stage 4 | India equation; festive effect not significant in sanity check (p = 0.25), kept as a test |

## 4. Dropped before selection

| Variable | Reason |
|---|---|
| 10-year nominal yield (`DGS10`) | Identity: nominal ≈ real (C1) + breakeven (C2). Adds no information. |
| WGC above-ground stocks | Not downloadable; also annual and slow-moving. |
| India import volumes | Official series distorted by unofficial inflows when duty is high (WGC, Nov 2026); not monthly-clean back to 2010. |
