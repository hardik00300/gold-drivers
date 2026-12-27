# Pre-registration note

Project: What drives monthly gold returns, 2010 to present
Written: 24 Nov 2026, at the end of Stage 0, before any model in Stages 1–6 has been estimated.
Purpose: fix the decisions that could otherwise be tuned to the results. Any later change to this note is logged at the bottom with the date and the reason.

## 1. Question and hypotheses

**Research question.** Which macroeconomic and market variables explain monthly gold price returns over 2010 to the present, and is the explanatory power of those variables stable across subsamples and structural breaks?

- **H1 (explanatory power):** a parsimonious subset of the pre-specified candidate pool explains a statistically significant share of monthly gold returns, and that explanatory power holds out-of-sample.
- **H2 (parameter stability):** the selected variables and their coefficients are not constant across the sample; break dates are estimated from the data, not assumed.
- **H3 (economic consistency):** each retained variable has an economic rationale for its sign and size, and the estimated relationship matches that rationale across subperiods.
- **H4 (India, proposed, to be confirmed):** India-specific variables (USD/INR, import duty, seasonal demand) explain the deviation of India's domestic gold return from the world return.
- **Forecasting (Stage 6):** scope to be agreed when we reach Stage 6. The data needed for it has been collected now; nothing about it is fixed here.

## 2. Data and sample

| Item | Decision |
|---|---|
| Dependent variable | `gold_ret` = 100 × Δln(gold price), World Bank Pink Sheet monthly average (LBMA-based) |
| Frequency | Monthly. Every daily/weekly series is averaged within the calendar month to match the gold price |
| Full sample | Jan 2010 – Oct 2026 (202 months) |
| Training sample | Jan 2010 – Dec 2019 (120 months). All selection decisions use only these months |
| Test sample | Jan 2020 – Oct 2026 (82 months). Not used for any choice of variables or specification |
| Missing data | No interpolation. A month missing any variable in a regression is dropped from that regression |
| Known gaps | Global EPU ends Jul 2026 (publication lag); CPI missing Oct–Nov 2025 (US government shutdown cancelled the release); RBI Mumbai price missing Aug 2013 – Mar 2014 and after Jun 2025 |

## 3. Candidate pool and expected signs

Signs were set from the literature in `docs/variables.md` before the Stage 0 diagnostics were run.

| # | Variable | Transformation | Expected sign |
|---|---|---|---|
| C1 | 10y real yield (TIPS) | change, bp | − |
| C2 | 10y breakeven inflation | change, bp | + |
| C3 | Broad trade-weighted dollar | 100 × Δln | − |
| C4 | Fed funds rate | change, bp | − |
| C5 | 2y Treasury yield | change, bp | − |
| C6 | US CPI | 100 × Δln, m/m | + |
| C7 | VIX | 100 × Δln | + |
| C8 | Global economic policy uncertainty | 100 × Δln | + |
| C9 | Geopolitical risk (GPR) | 100 × Δln | + |
| C10 | S&P 500 | 100 × Δln | − or 0 |
| C11 | Brent crude | 100 × Δln | + |
| C12 | Trade policy uncertainty | 100 × Δln | + |

## 4. Estimation

- **Model:** OLS of `gold_ret` on contemporaneous changes in the candidates, with a constant.
- **Standard errors:** Newey–West (HAC), 4 lags for the training sample (rule: floor(4 × (T/100)^(2/9)), T = 120), recomputed with the same rule for other samples.
- **Significance level:** 5%, two-sided.

## 5. Variable selection rule (H1)

Applied to the training sample only.

1. **General-to-specific:** start with all 12 candidates; repeatedly drop the variable with the highest HAC p-value until every remaining variable has p < 0.05.
2. **LASSO:** standardise the candidates on the training sample; choose the penalty by expanding-window time-series cross-validation (5 folds) using the 1-standard-error rule; keep variables with non-zero coefficients.
3. **Final model:** variables selected by **both** methods. If the intersection is empty, the general-to-specific set is used and this is reported.
4. Every candidate's result (coefficient, p-value, LASSO status, kept/dropped) is reported, including the rejected ones.

## 6. Out-of-sample test (H1)

- **Primary:** coefficients estimated on 2010–2019 are applied unchanged to 2020–Oct 2026, using each month's actual factor changes (an explanation test, not a forecast).
- **Metrics:** out-of-sample R² against the training-sample mean return as benchmark; RMSE of the model vs the benchmark.
- **Secondary:** expanding-window re-estimation month by month over the test period.
- **H1 is supported** if the out-of-sample R² is positive and the model's RMSE is below the benchmark's.

## 7. Stability and breaks (H2)

- **Rolling regressions:** 36-month window on the final model, full sample.
- **CUSUM** of OLS residuals, full sample.
- **Bai–Perron** multiple break test (R `strucchange`), full sample: 15% trimming, at most 5 breaks, number of breaks chosen by BIC; sup-F test for any break; Chow test at each estimated date. Break dates are estimated, not imposed (2022 is not assumed).
- **H2 is supported** if at least one break is significant at 5%.

## 8. Economic consistency (H3)

- For each retained variable: does the estimated sign match Section 3, in the full sample and in each regime defined by the Section 7 breaks?
- A variable is **consistent** if its sign matches in the full sample and is not significantly reversed (5%) in any regime.

## 9. Dedicated Stage 2 tests

- **Zero-rate split:** months with fed funds below 25 bp (`F_zero_rate`, 96 months) vs the rest. Compare model fit in each group; list the largest absolute gold moves in zero-rate months and which variables moved instead.
- **ETF flows, lead or follow:** Granger causality in both directions between global ETF flows (tonnes) and `gold_ret`, lags chosen by BIC up to 6, before and after the estimated breaks.
- **Central bank buying:** reported net purchases (tonnes, IMF IFS via WGC) used to describe regimes. June 2015 is flagged as a one-off disclosure (`F_cb_lumpy`) and excluded from any test using this series; months with incomplete reporting (`F_cb_incomplete`) are excluded.

## 10. Stage 0 diagnostic results that inform these choices

- **Stationarity:** all transformed series pass ADF (p < 0.05) and KPSS (p > 0.05) in the training sample, except:
  - Fed funds changes (ADF p = 0.45 in training): the series is mostly zero for 2010–15, then steps up. KPSS does not reject. This is a step pattern, not a unit root, so it is kept in changes.
  - CPI changes, full sample (KPSS p = 0.01): the 2021–22 inflation surge shifts the mean. Kept; it is a candidate break for Stage 2.
- **Collinearity (training sample):** all VIFs are below 4 (highest: S&P 500 at 3.78). No variable is dropped for collinearity. Highest pairwise correlation: VIX vs S&P 500, −0.77.
- **For transparency:** the diagnostics script also printed each candidate's simple correlation with gold returns in the training sample. These were not used for any decision above; selection follows Section 5.

## 11. Data-quality notes

- **Central bank buying is understated.** It covers only purchases reported to the IMF (about 350–435 t a year in 2021–25), against WGC estimates of total central bank demand above 1,000 t a year in 2022–24 ([WGC, Gold Demand Trends FY2024: Central banks](https://www.gold.org/goldhub/research/gold-demand-trends/gold-demand-trends-full-year-2024/central-banks)). The number of reporting countries also fell from about 155 (2010) to about 120 (2025).
- **Monthly average vs month-end gold.** Monthly returns from the average price and from the month-end futures price correlate only 0.67. Stage 5 repeats the main model on month-end prices.
- **SPDR GLD archive** downloaded as a PDF rather than data; not needed, since the WGC ETF file covers all funds.

## 12. Amendment 1: extended pool and split-training search (Stage 1b)

Written 29 Nov 2026, before any of the new variables were downloaded or estimated. The original Stage 1 result (Sections 5–6: real yield only, out-of-sample R² 0.07) stays on record as the pre-registered headline.

**Why.** Stage 1 explained 32% of monthly moves in training but 7% in the test period. A review of 2010–2019 market commentary and WGC reports named drivers that are not in the original pool.

**New non-circular candidates** (expected sign in brackets):

| # | Variable | Transformation | Sign | Commentary basis |
|---|---|---|---|---|
| N1 | Italy minus Germany 10y yield spread | change, bp | + | Euro debt crisis 2010–12 |
| N2 | Fed total assets | 100 × Δln | + | QE and debasement fears 2010–14 |
| N3 | St. Louis Fed Financial Stress Index | change | + | Bank and funding stress 2011, 2016 |
| N4 | US dollar vs emerging-market currencies | 100 × Δln | − | EM stress 2015–16, 2018 |
| N5 | Chinese yuan per US$ | 100 × Δln | − | China devaluation 2015; Chinese demand |
| N6a | Germany 10y yield | change, bp | − | Negative-yielding debt 2016, 2019 |
| N6b | Japan 10y yield | change, bp | − | Negative-yielding debt 2016, 2019 |
| N7 | Momentum: gold return over the previous 3 months | sum of 100 × Δln, t−3 to t−1 | + | Trend-following 2016, 2019 (also WGC GRAM) |

**Circular block** (partly part of the price move itself; reported separately, never used to choose Model A): ETF flows North America + Europe (tonnes), ETF flows Asia (tonnes), change in CFTC managed-money net position (% of open interest). Asian consumer demand and WGC total central bank demand are quarterly and go to the Stage 2 quarterly model.

**Search rule (the author's split-training proposal):**
1. Fit sample Jan 2010 – Dec 2014 (60 months); validation sample Jan 2015 – Dec 2019 (60 months); test sample Jan 2020 – Oct 2026, used once.
2. The real yield is always included. Every combination of up to 3 further variables from the 19 non-circular candidates (11 original + 8 new) is fitted on the fit sample: 1,160 models.
3. Each model is scored on the validation sample by out-of-sample R² against the fit-sample mean return. The highest score is **Model A**. The number of models tried is reported.
4. Model A is re-estimated on 2010–2019 and tested once on 2020–Oct 2026, as in Section 6.
5. **Model B** = Model A + the circular block, re-estimated on 2010–2019 and tested the same way.
6. For Models 0 (pre-registered), A and B: training and test R², Shapley share of explained variance per variable, and yearly contributions including the unexplained part.

**Two data designs, both reported:**
- **Average (main):** gold = World Bank monthly average; daily and weekly series averaged within the month.
- **Month-end (parallel):** gold = SPDR Gold Shares (GLD) last close of the month (tracks the LBMA price; 0.40% a year fee); daily and weekly series taken at their last value in the month. The WGC's daily LBMA history is no longer available (removed at ICE's request), hence GLD.
- Monthly-only series (CPI, uncertainty indices, OECD bond yields, fed funds) are whole-month values and are used as-is in both designs.

**Caution recorded in advance:** picking the best of 1,160 models on 60 validation months will flatter Model A's validation score. The test-period result is the honest measure.

## 13. Amendment 2: proxies for the exception-month causes (Stage 1c)

Written 2 Dec 2026, after the exception-month research (outputs/exceptions/) and before any of the proxies below were built or estimated.

**Why.** The 25 robust exception months point to causes the pool does not measure: Asian demand and central banks, geopolitical shocks as spikes, market-structure dislocations, and fiscal/debasement worries.

**New candidates** (expected sign in brackets):

| # | Variable | Construction | Sign | Cause it targets |
|---|---|---|---|---|
| N8 | China local premium, % of gold price | WGC daily premium (US$/oz) ÷ gold price × 100; level | + | Asian (Chinese) demand pressure |
| N9 | Change in China premium | monthly change of N8, percentage points | + | Asian demand, shift |
| N10 | Geopolitical shock | ln(GPR ÷ its average over the previous 12 months) × 100 | + | Geopolitical spikes (the monthly % change in C9 misses level shocks) |
| N11 | Futures-over-spot premium | ln(COMEX GC=F ÷ GLD), minus its trailing 250-day median, × 100 | + | Market-structure dislocations (2020, 2025 tariffs) |
| N12 | 10y term premium change | Kim–Wright, bp (moved from robustness) | + | Fiscal / debasement worries |
| N13 | Reported central bank buying | IMF IFS via WGC, tonnes; June 2015 and incomplete-reporting months set to missing | + | Central banks |

- **Daily premiums (N8, N11):** monthly mean in the average design; mean of the last 5 trading days in the month-end design (the last single day is too noisy).
- **India premium:** starts Jan 2012, so it cannot enter the 2010–14 fit sample. Used descriptively only (exception months, 2012+).
- **Not built:** Fed-meeting-day 2y yield surprise (needs a verified FOMC calendar). Deferred.

**Tests (same split as Amendment 1: fit 2010–14, validate 2015–19, test 2020–Oct 2026 once):**
1. **Model A2 (search):** real yield always in; every combination of up to 3 others from the 25 non-circular candidates (19 + N8–N13): 2,626 models. Best validation score wins.
2. **Model T (theory, not chosen by the data):** real yield + dollar + N8 + N10 + N11 + N12 + N13, one proxy per researched cause. Reported whatever its score.
3. **Model B2:** A2 + circular block (ETF West, ETF Asia, CFTC change).
4. **Measures:** test-period R²; unexplained points per year 2022–25; share of the gap in the 25 robust exception months that each model closes (compared with Model A from Amendment 1).

## 14. Amendment 3: Stage 2 redesigned around buyers (Stage 2)

Written 2 Dec 2026, after the exploratory dip analysis (outputs/dips/, not pre-registered) and before any Stage 2 model below was built or estimated. Replaces Sections 7 and 9 as the Stage 2 plan; Section 7's break-test settings are kept inside part A.

**Why.** Real yield and the dollar predict gold's direction but not its size after 2022 (Stage 1–1c). The exception months point to *who* was buying (central banks, Asia, Western funds). Stage 2 therefore measures each buyer: how much of gold's move it explains, how it reacts to price, and whether its current state gives usable odds for the next move.

**New hypotheses**
- **H5 (buyers changed):** the price sensitivity of at least one buyer group (central banks, Asian investors, Western investors, jewellery) differs significantly between the two regimes.
- **H6 (buyer states give odds):** indicators known at the end of a month, describing trend and buyer state, predict the direction of gold over the next 3 months better than the base rate, out-of-sample.

### Part A: when did relationships change (break tests)
- Models: Model 0 (real yield) and Model A (Amendment 1), monthly, average design; month-end design as a check.
- Tests as in Section 7: 36-month rolling regressions, CUSUM, Bai–Perron (15% trimming, at most 5 breaks, BIC, sup-F, Chow at each date). Tool: R `strucchange` (run on the author's laptop if not available in the workspace), or a Python implementation with identical settings checked against it on the same data.
- **Regime split used in Parts B–C:** the first significant Bai–Perron break. If none is significant, the default split is 2010–21 vs 2022–26 (start of the post-sanctions central bank buying). Both are reported.

### Part B: who explains how much (quarterly buyer model, explanatory only)
- **Data:** WGC Gold Balance, Q1 2010 – Q3 2026 (67 quarters). Return = 100 × Δln(quarterly average LBMA price, same table). Regional ETF flows built from the monthly WGC holdings file, summed to quarters.
- **Buyer variables (tonnes):** Western ETFs (North America + Europe), Asian ETFs, bar & coin, central banks (WGC), jewellery consumption. Each is entered as **excess demand** = this quarter's tonnes minus the average of the previous 4 quarters (one rule for all; removes the trend in central bank and jewellery demand).
- **Not entered:** OTC and other (a balancing item, not a buyer), technology (small, stable), recycling (supply; reported descriptively).
- **Model:** gold return = real yield change + dollar change + the 5 buyer variables. HAC errors.
- **Estimated on:** full sample, and each regime separately.
- **Outputs:** coefficients; Shapley share per buyer; yearly contribution in % points per buyer plus unexplained (same table format as Stage 1b).
- **Reading the sign:** positive = the buyer pushes price (price-setter); negative = the buyer reacts to price (buys dips / sells rallies). No sign is assumed in advance.
- **Caution recorded in advance:** same-quarter flows are circular. Part B explains past moves; it is not used to predict. Train 2010–19 / test 2020–26 R² is reported for information only.

### Part C: how each buyer reacts to price (price sensitivity, tests H5)
- For each buyer: excess demand = a + b1 × gold return (same quarter) + b2 × drawdown from the 4-quarter high, + regime interactions on b1 and b2.
- Monthly version where data exists: central banks (IMF, `F_cb_lumpy` and `F_cb_incomplete` months excluded), Western and Asian ETFs, CFTC positioning change, China premium change; drawdown from the 12-month high.
- **Reported as:** tonnes bought per 5% fall in gold, per regime.
- **H5 is supported** if at least one regime interaction is significant at 5% (HAC), for any buyer.

### Part D: buyer-state odds (predictive, tests H6)
- **Outcome:** gold higher after 3 months (main) and 6 months (check), month-end design (GLD), so the start price is a real tradable price.
- **State indicators, all known at the end of month t:**

| # | Indicator | Definition |
|---|---|---|
| S1 | Drawdown band | gold vs its 12-month high: <2%, 2–5%, 5–15%, >15% below |
| S2 | Real yield falling | 3-month change in the 10y real yield < 0 |
| S3 | Dollar falling | 3-month change in the broad dollar < 0 |
| S4 | Central bank buying mode | IMF reported buying in the 3 months to t−2 above its prior 12-month pace (2-month lag = publication delay) |
| S5 | Positioning crowded | CFTC managed-money net % of open interest above its 80th percentile of the previous 3 years |
| S6 | China demand firm | China premium, mean of last 3 months, above its previous 12-month mean |
| S7 | Western ETF inflow | Western ETF flow over the last 3 months > 0 |

- **Model:** logistic regression of the outcome on S1–S7, fitted on 2010–19, tested once on 2020–26.
- **Benchmark:** the 2010–19 frequency of "gold up after 3 months" (base rate).
- **Measures:** Brier skill score vs the base rate, AUC, calibration (predicted vs actual frequency in 5 bins). Because 3-month windows overlap, confidence intervals come from a block bootstrap (block = 6 months), and a non-overlapping check uses every third month only.
- **State tables:** P(up) for each S1 band × each of S2–S7, shown only for cells with at least 10 months.
- **H6 is supported** if the test-period Brier skill score is above 0 and its 90% bootstrap interval excludes 0.

### What is not changed
- Stage 1 results and the fit / validate / test splits stand. The dip analysis in outputs/dips/ stays exploratory; Part D is its pre-registered test.
- Stage 6 forecasting scope is still to be agreed; Part D is its first input.

## 15. Amendment 4: robustness checks before Part D (Stage 2)

Written 3 Dec 2026, after Parts A–C and before any test below was run. Purpose: check the weakest Part B–C findings (who moves first; whether the central bank result depends on estimated data; whether specific events moved gold). Same regime split (from Jan 2022).

### Check A: who moves first (lead-lag, monthly, month-end design)
- Series: Western ETF flow, Asian ETF flow (tonnes), central banks (IMF, flagged months excluded), CFTC positioning change, China premium change.
- **Chasing test:** flow_t on gold returns t−1..t−3, controlling for flow t−1..t−3. Statistic: sum of the 3 return coefficients (flow response to a 5% rise over the past 3 months) and a joint F-test.
- **Leading test:** gold return t+1 on flow_t, controlling for gold return t..t−2. Statistic: next-month return per 1 SD of flow, and its p-value.
- HAC errors; each regime separately. A buyer "chases" if the chasing test is significant at 5%, and "leads" if the leading test is.

### Check B: central bank data sources
- Quarterly central bank buying from three sources: WGC total, IMF reported (monthly, summed; a quarter is dropped if any month is flagged), and the unreported part (WGC minus IMF).
- Re-run the Part C model on each (excess vs previous 4 quarters). Report the response to a 5% fall from the high, per regime.
- The Part C claim "central banks buy dips much harder after 2022" stands as **robust** only if IMF-reported buying also shows a larger post-2022 response; otherwise it is reported as resting on WGC estimates.

### Check D: event study (daily)
- Gold: daily COMEX futures close (GC=F). Expected return from a regression of daily gold returns on daily changes in the 10y real yield and the broad dollar, estimated over trading days −260 to −11 before each event.
- Abnormal return = actual minus expected. Windows: [0, +1], [0, +5], [0, +20] trading days. t-statistic = CAR / (residual SD × √window length).
- Events (day 0 = first trading day on or after the date):

| Date | Event |
|---|---|
| 2021-08-17 | US freezes Afghan central bank reserves |
| 2022-02-28 | Western sanctions freeze Bank of Russia reserves (announced 26 Feb) |
| 2022-12-07 | PBoC reports its first gold purchase since 2019 |
| 2024-06-07 | PBoC reports a pause in gold buying after 18 months |
| 2024-12-09 | PBoC reports resumed buying (announced 7 Dec) |
| 2025-02-07 | China lets insurers invest in gold (pilot) |

- Expected sign: positive for all except the PBoC pause (negative). Reported as evidence, not a formal hypothesis test, given 6 events.

## 16. Amendment 5: Stage 6, scenario odds and price-level (technical) signals

Written 3 Dec 2026, after Stage 2 Part D (H6 not supported) and before anything below was run, except the quick look at the technical signals on 2010–26 described in 6B.

### 6A. Scenario tool ("if real yields and the dollar move like this, what happens to gold?")
- **Data:** month-end design (GLD return; month-end changes in the 10y real yield, bp, and the broad dollar, %).
- **Model, per regime:** gold return = a + b × real-yield change + c × dollar change. Regime 1 = 2010–21, regime 2 = 2022–26 (Part A break). Horizons: 1 month, and 3 months (3-month changes, overlapping, HAC lags = 3).
- **Outputs per scenario** (grid: real yield −50, −25, 0, +25, +50 bp × dollar −3, −1.5, 0, +1.5, +3 %): expected gold move; 10th–90th percentile range (fitted value + the regime's empirical residuals); chance gold rises (share of residuals above minus the fitted value).
- **H7 (scenario odds hold out-of-sample):** fit on 2010–19 only; on 2020–26, given the factor moves that actually happened, compute the scenario chance of a rise each month. H7 supported if its Brier skill vs the 2010–19 base rate is > 0 with the 90% block-bootstrap interval (6-month blocks) excluding 0 (1-month horizon; 3 months reported as a check). Out-of-sample R² of the expected move is also reported.
- The regime-2 tool cannot be tested on later data; it is reported as indicative.

### 6B. Support, resistance and breakout signals
- **Disclosure:** the five signals below were looked at once on 2010–26 GLD data (3 Dec 2026, working notes; trend and momentum showed no edge, support/breakout/resistance showed +15–20 points in both 2010–19 and 2020–26 on 9–20 months each). That period is therefore not a clean test. The **confirmation sample is Aug 2001 – Sep 2009**, never looked at.
- **Price:** COMEX front-month gold futures (GC=F) daily close from Aug 2000 (`yahoo_gold_futures_long.csv`); signals at month end; outcome = higher 3 months later.
- **Signals (on = 1):**
  - T1 trend: month-end close above the average of the last 10 month-end closes.
  - T2 momentum: 12-month log return > 0.
  - T3 near support: month-end close less than 3% above the lowest daily close of the last 6 months.
  - T4 near resistance: month-end close within 1% below the highest daily close of the last 12 months.
  - T5 breakout: month-end close above the highest daily close of the previous 12 months (excluding the current month).
- **Test:** difference in P(up after 3 months) between on and off months. P-values from a moving-block bootstrap (6-month blocks, 5,000 draws): one-sided in the direction seen on 2010–26 for T3–T5, two-sided for T1–T2. Holm correction across the five signals.
- **A signal is confirmed** if its Holm-adjusted p < 0.10 in 2001–09 and the difference has the same sign in 2001–09, 2010–19 and 2020–26. Cells with fewer than 10 "on" months are reported but cannot confirm.
- Check: GC=F and GLD signals agree from Nov 2005 (GLD launch + 12 months).

## 17. Amendment 6: are the 2022 rules breaking down in 2026? (Stage 6C)

Written 4 Dec 2026, before the tests below were run. **Disclosure:** one look already taken (working notes, 3 Dec): with month-end data, the 2022–26 rules overpredicted gold by 2.2% a month in Jan–Oct 2026 and the 2010–21 rules by 0.3%; rules fitted on 2022–25 got 2026's direction right in 6 of 10 months.
- **Model:** month-end gold return = a + b × real-yield change + c × dollar change, on 2022-01 – 2026-10 (sample unchanged; data ends Oct 2026 for consistency with all earlier stages).
- **Test 1 (decision):** Chow test for a break at Jan 2026 (HAC-robust Wald test on 2026 shifts in a, b, c). "2022 rules breaking down" if p < 0.05.
- **Test 2:** recursive (forward) CUSUM of the 2022–25 rules through 2026; reported, not decisive.
- **Test 3 (descriptive):** rolling 24-month real-yield and dollar coefficients through Oct 2026; buyer indicators in 2026 vs 2022–25 (central bank buying mode share, IMF tonnes a month, Asian and Western ETF flows, China premium).
- With 10 months, a non-significant Test 1 means "not yet detectable", not "no change".

## 18. Amendment 7: running floor and ceiling, and the fingerprints of extreme moves (Stage 7)

Written 7 Dec 2026, before anything below was run. Already seen (working notes, 7 Dec): the record months and years listed below, and that a new record low month occurred once (Oct 2008) and a new record high month three times since 2005. Final claims are stated as odds, not certainties.
- **Data:** COMEX gold futures (GC=F) month-end closes, Aug 2000 – Oct 2026 for all tests; latest reading at end-Nov 2026. Factors from 2000 where they exist (`fred_*_long.csv`, CFTC from 2006, ETF holdings and China premium from 2003, IMF central banks from 2002). 1971–1999 World Bank monthly averages only as a labelled check on the size of extremes (averaging makes them look smaller).

### 7A. Running floor and ceiling
- At each month t: **floor** = worst 1-month return seen up to t; **ceiling** = best; same for 12-month returns (overlapping windows). As price levels: price at t × (1 + record move). The record updates whenever it is broken.
- Second, narrower band: running 5th and 95th percentiles (1-in-20 months).
- **Volatility-scaled version:** each past move divided by the volatility before it (daily returns over the previous 3 months); floor = worst scaled move × current volatility. Kept only if it is breached no more often than the plain record band **and** is narrower on average; otherwise dropped.
- **Test** (from Aug 2005, after a 5-year burn-in): how often the next month (or next 12 months) breaks each band. The 1-in-20 bands should be broken about 5% of the time each side.

### 7B. Fingerprints of extreme moves
- **Extremes:** the 10 worst and 10 best months (2000-09 – 2026-10); the 5 worst and 5 best non-overlapping 12-month periods.
- **Fingerprint** = factor values at the end of the month before each extreme began:

| # | Factor |
|---|---|
| F1 | Real yield, 3-month change (bp) |
| F2 | Real yield level |
| F3 | Dollar, 3-month change (%) |
| F4 | VIX |
| F5 | Gold stretch: % above its 12-month average price |
| F6 | Gold's own 3-month return |
| F7 | Gold volatility, last 3 months |
| F8 | Futures positioning, percentile of the previous 3 years |
| F9 | Western ETF flow, last 3 months |
| F10 | Central bank buying mode (Part D rule) |
| F11 | China premium vs its previous 12-month mean |
| F12 | Geopolitical risk shock (N10) |
| F13 | Financial stress index |

- **Crash zone / rally zone:** each factor expressed as its percentile in its own history up to t. A factor is "in the crash zone" if it sits in the same outer 20% (top or bottom) as the median of the crash fingerprints; likewise for rallies. **Score** = number of factors in the zone, out of those available.
- **Confirmatory-signal test (expanding, no look-ahead):** at each month t from Jan 2010, fingerprints use only extremes that happened before t, and percentiles use data up to t. Outcome: next month is a big fall (in the worst 10% of all months up to t), or a big rally (best 10%). Measures: chance of a big move by score, and AUC with a 90% block-bootstrap interval (6-month blocks). **The score counts as a useful warning signal if AUC > 0.5 and its 90% interval excludes 0.5.**
- **Matched vs unmatched extremes:** each extreme's own score. Extremes with a low score are labelled "shock-driven", with the cause from news and our exception notes.
- **Latest reading (end-Nov 2026):** floor and ceiling for next month and next year, today's factor values next to the crash and rally fingerprints, and today's scores.

## 19. Amendment 8: causal effect of rates on gold, from Fed and CPI days (Stage 8)

Written 7 Dec 2026, before running.
- **Events:** scheduled FOMC statement days and CPI release days, 2010–2026 (dates from the Federal Reserve and BLS calendars), plus unscheduled FOMC moves (e.g., March 2020).
- **Daily data:** GLD close (4 pm New York, after the 2 pm FOMC statement); 10y real yield (DFII10) and 2y yield (DGS2) daily changes in bp; broad dollar daily % change.
- **Method 1:** gold's return on event days regressed on the real-yield and dollar changes that day (on those days rate moves are driven by the news, so reverse causality is smaller).
- **Method 2 (identification through heteroskedasticity, Rigobon 2003):** effect = [cov(gold, real yield) on event days − on all other days] ÷ [var(real yield) on event days − on other days], with a block-bootstrap 90% interval.
- **Per regime:** 2010–21 and 2022–26.
- **H8:** rates move gold causally (method 2 effect < 0, interval excludes 0, in 2010–21), and the effect is smaller after 2022 (interval for the difference excludes 0).

## 20. Amendment 9: Fed policy and inflation in the crash fingerprint (Stage 7, extension)

Written 7 Dec 2026, after the Stage 7 results (Section 18) were seen and before anything below was run. Stage 7's pre-registered result stands as reported; this is a separate test.
- **New factors** (end of month, same percentile and zone rules as F1–F13):
  - F14 expected Fed direction: 2y Treasury yield minus effective fed funds rate (pp); negative = cuts priced.
  - F15 inflation trend: 3-month change in CPI year-on-year inflation (pp).
  - F16 inflation expectations: 3-month change in the 10y breakeven (bp).
- **Test:** the Section 18 expanding confirmatory-signal test, re-run with F1–F16. The Fed/inflation factors **improve** the crash warning if the AUC difference (F1–F16 minus F1–F13) is > 0 with its 90% block-bootstrap interval (paired draws) excluding 0. Same for rallies.
- **Scenario layer:** the 1-month floor, ceiling and 1-in-20 band are shown shifted by a Fed-day real-yield surprise of ±10 and ±25 bp, using the Stage 8 Fed-day effect (−1.43% per +10 bp, 2010–21; −1.52%, 2022–26).
- **Exploratory:** among months with crash score ≥ 3, the chance of a big fall next month when the Fed cut rates that month vs when it did not (fed funds change); reported as indicative (few months).

## 21. Amendment 10: Fed decision scenarios and gold (Stage 9, exploratory)

Written 8 Dec 2026, before running. Exploratory and descriptive (no pass/fail hypothesis); its numbers feed the Stage 7 scenario layer and the final write-up. Disclosed beforehand: news and commentary read on 8 Dec (WGC May 2026 commentary, Fortune 4 Dec 2026, news on the Sep–Oct 2026 FOMC meetings); the Fed hiked in Sep 2026 and a December hike is priced.
- **Events:** 193 FOMC statements, Jan 2004 – Oct 2026 (Federal Reserve calendars), including unscheduled moves.
- **Gold:** COMEX futures, return from the close before the statement to the close the day after ([0, +1]), because futures settle before the 2 pm statement; also [0, +5] and [0, +20] trading days. GLD day-0 close (4 pm) as a check from 2005.
- **Decision:** change in the effective fed funds rate (mean of the 5 days after minus the 5 days before), rounded to 25 bp: hike, hold or cut.
- **Surprise:** 2y Treasury yield change on the statement day: hawkish > +5 bp, dovish < −5 bp, otherwise in line.
- **Outputs:**
  1. Scenario matrix (decision × surprise): number of meetings, average gold move, share negative, worst move, 20-day move.
  2. Hiking and cutting cycles: gold from 6 months before to 12 months after the first hike (Jun 2004, Dec 2015, Mar 2022, Sep 2026) and the first cut (Sep 2007, Jul 2019, Sep 2024); gold over each full cycle.
  3. Do Fed days start crashes? Share of gold's 50 worst 2-day moves on Fed days vs the share expected by chance; chance of a big 20-day fall (worst 10%) after hawkish vs other meetings; months with a hawkish meeting among Stage 7's high-crash-score months.
  4. December 2026 meeting: the matrix applied to the four likely outcomes (hike in line, hike with hawkish guidance, hike with dovish guidance, surprise hold), combined with the end-Nov 2026 floor and ceiling.

## 22. Amendment 11: December 2026 live test of our own predictions

Written 25 Dec 2026. The 9 Dec FOMC meeting has happened, but no December price, yield or news about it has been looked at. Every prediction tested below was saved before 9 Dec (outputs/stage7, stage7_fed, stage9 and stage6a, dated 7–8 Dec). Nothing in those files is re-estimated.

**Part 1: the 9 Dec Fed meeting** (run once daily data to ~24 Dec is in)
- Classify the meeting with the Stage 9 rules: decision from the fed funds rate; surprise from the 2y yield change that day (hawkish > +5 bp, dovish < −5 bp).
- Compare gold's 2-day move (COMEX futures, close of 8 Dec to close of 10 Dec) with the Stage 9 cell for that outcome: average, share negative, and the cell's historical range.
- One meeting is one observation: reported as a check, not a pass/fail test.

**Part 2: December as a month** (run after the 31 Dec close)
- **Bounds (Stage 7):** is the end-December futures close inside the end-Nov 1-in-20 band ($3,429–$3,997) and inside the record floor/ceiling ($3,006–$4,174)? Also the band shifted for the Fed outcome actually seen (Stage 7 extension and Stage 9 tables).
- **Crash warning (Stage 7):** the end-Nov crash score was 4 of 5 (historical chance of a big fall ≈ 24%). Was December a big fall (below the 10th percentile of all months to Nov 2026)?
- **Scenario odds (Stage 6A):** given December's actual real-yield and dollar changes, the chance of a rise under the 2010–21 and the 2022–26 rules, against what gold did.
- Reported together as a one-month live check. No model is changed because of it.

## 23. Amendment 12: India (H4), confirmed and specified (Stage 11)

Written 26 Dec 2026, before running. **Already seen:** the early sanity checks (India-world correlation 0.959; premium about 10%, 14% and 5% at duties of 10%, 15% and 6%; festive months p = 0.25), quarterly averages of the WGC Indian premium, and WGC/Reuters commentary that Indian prices went to a deep discount after the May 2026 duty hike. The monthly tests below are therefore partly confirmatory of known patterns; the pass-through paths, the return split and the out-of-sample test have not been seen.

**Data.** Mumbai price: RBI Handbook (Apr 2009 - Apr 2026; Aug 2013 - Mar 2014 missing). London price: same table, US$. USD/INR: FRED DEXINUS, monthly average. Premium = Mumbai / (London x USD/INR per 10 g) - 1. WGC Indian premium (US$/oz against the landed, duty-paid price): daily, Jan 2012 - Nov 2026. Duty: headline customs duty, day-weighted within the month: Rs 300 per 10 g from 27 Feb 2010 (Rs 200 before), 2% from 17 Jan 2012, 4% from 17 Mar 2012, 6% from 21 Jan 2013, 8% from 5 Jun 2013, 10% from 13 Aug 2013, 12.5% from 5 Jul 2019, 10.75% from 2 Feb 2021, 15% from 1 Jul 2022, 6% from 24 Jul 2024, 15% from 13 May 2026.

**11A. H4 test (monthly changes).** Dependent variable: Indian minus world gold return, after converting at USD/INR (the rupee is removed first because its effect is arithmetic, not a finding). Regressors: duty change, rupee change, Diwali month, Akshaya Tritiya month, world gold return. HAC errors.
- H4 supported if the India-specific variables (duty, rupee, two festivals) are jointly significant at 5% AND the model fitted on data to Dec 2019 has out-of-sample R2 > 0 on Jan 2020 - Apr 2026. Each variable's own p-value is reported, and the joint test is repeated without duty.
- Level version, descriptive: premium on duty, for the size of the pass-through.

**11B. Duty pass-through (daily).** For each duty change since 2013: pass-through at h trading days = [(1+d1)(1+p_h) - (1+d0)(1+p_0)] / (d1 - d0), with p = WGC premium as a share of the landed price and p_0 its 20-day mean before the change; p_h = 5-day mean. h = 5, 20, 60, 120. Hikes and cuts compared. Aug 2013 is shown but not averaged (import curbs, the 80:20 rule).

**11C. What an Indian buyer earned.** Log return of the Mumbai price split into world gold in dollars, the rupee, duty and the leftover; by year and in total.

**11D. Local demand signal (secondary).** WGC premium (% of landed price, monthly, excluding Aug 2013 - Nov 2014 and the 6 months after each duty change) on the 3-month change in the rupee world price and the two festival months. Negative = Indian buyers step back when prices rise.

## 24. Amendment 13: the combined monthly forecast (Stage 12)

Written 26 Dec 2026, before anything below was run. Approved by the author on 26 Dec 2026, before anything was run.

**What it is.** One page per month, made from the previous month-end futures close, with four parts: (1) price range for the next month, (2) chance of a big fall, (3) odds by real-yield and dollar scenario, (4) Fed line if a meeting falls in the month. No unconditional "up or down" call: H6 failed.

**Honesty note.** The parts were designed after looking at 2010-26, so the backtest is only pseudo-out-of-sample: at each month it uses past data only, but the design choices have seen the period. The clean test is the live log (12E), starting with January 2027.

**12A. Price range.** Next-month return quantiles 5, 10, 25, 50, 75, 90, 95.
- R0 (base): quantiles of all past months since Sep 2000.
- R1: R0 mixed half-and-half with past months in the same crash-score group (0-1, or 2 and above).
- R2: R0 with past moves scaled by volatility (past move / volatility before it x current volatility). Stage 7 dropped volatility for the record floor and ceiling; this is a different test (accuracy of the whole range), run once.
- R3: R1 and R2 together.
- Backtest Jan 2012 - Nov 2026. Measure: average quantile (pinball) loss. A version replaces R0 only if its loss is lower with a 90% block-bootstrap interval (6-month blocks) excluding 0; if several do, the lowest loss. Otherwise R0 is used. Coverage of the 80% and 90% bands is reported for all four.

**12B. Chance of a big fall.** Share of past months with the same crash-score group (0, 1, 2, 3+) that were followed by a big fall, pulled toward the overall share by adding 20 months at the overall share. Same backtest. Stage 7 showed the score ranks months well (AUC 0.70); this asks whether the percentages are right: Brier skill vs the running overall share, 90% interval. If it is not above 0, the page shows the score as "higher / normal / lower than usual" with no percentage.

**12C. Scenario odds.** Stage 6A model under the old rules (2010-21) and the new rules (2022 on), shown side by side, plus their equal-weight average as the headline. Check on Jan 2023 - Nov 2026 with rules refitted each month on past data and the actual yield and dollar moves: Brier skill of old, new and average vs the running base rate. The average stays the headline unless one set of rules beats it with a 90% interval excluding 0.

**12D. Fed line.** Stage 9 averages for the possible outcomes, with the number of past meetings. Known limit stated on the page: a meeting can carry two opposite surprises (9 Dec 2026).

**H9 (the combination adds something):** supported if R1, R2 or R3 passes the 12A rule, or 12B has Brier skill above 0 with its 90% interval excluding 0.

**12E. Live log.** Each forecast is saved with its date in outputs/stage12/live/ and never edited. After each month: inside or outside the 80% and 90% bands, big fall or not, and the scenario odds given the actual moves. Reviewed after 6 and 12 months. One month never proves or disproves anything.

**Inputs.** Month-end futures close, FRED series, CFTC, and WGC ETF holdings, central bank and China premium files. A factor uses its latest value if it is at most 3 months old, otherwise it is left out and the page says so.

## 25. Amendment 14 (27 Dec 2026): Stage 13, final check (post hoc)

Not pre-registered: written after all results were seen, to try to break them. It can only lower confidence in a claim or leave it; the pre-registered pass/fail results stay on record.

- Every script is re-run from the raw data and compared with the saved results.
- Claims resting on few observations (H5: 13-19 quarters; Stage 6C: 10 months; the 2022 break) are retested with a wild bootstrap (null imposed, sign blocks of 1, 2 and 4 periods, largest p kept) and with simulated data without an effect (AR(1), separate variance per period).
- The Stage 2B buyer model is compared with shuffled buyers and with left-out quarters.
- New exploratory test: gold 0, 5, 10 and 20 trading days after Fed and CPI days, before vs after 2022.
- Wording used: "holds" if both harder tests give p < 0.05, "suggestive" if one does, "not established" if neither does.

## Change log

| Date | Change | Reason |
|---|---|---|
| 24 Nov 2026 | First version | End of Stage 0 |
| 25 Nov 2026 | Added WGC quarterly central bank demand (Gold Demand Trends tables, Q1 2010 – Q3 2026) for Stage 2: true size and regime definition; IMF-reported monthly series kept for timing. Approved by author before Stage 1 | IMF-reported buying covers only ~69% of WGC total in 2011–21 and ~38% in 2022–25 |
| 29 Nov 2026 | Amendment 1 (Section 12): 8 new candidates from the 2010–19 commentary review, split-training search, circular block reported separately, month-end design added | Stage 1 test-period R² fell to 0.07; author requested a wider pool and a train/validation split. Written before the new data was downloaded |
| 2 Dec 2026 | Amendment 2 (Section 13): proxies N8–N13 for the exception-month causes; Model T added | Exception-month research identified causes not measured by the pool. Written before the proxies were built |
| 2 Dec 2026 | Amendment 3 (Section 14): Stage 2 redesigned around buyers: break tests (A), quarterly buyer model (B), buyer price sensitivity (C, H5), buyer-state odds (D, H6). Replaces Sections 7 and 9 as the Stage 2 plan | Exception months and the dip analysis showed that who is buying, not only rates and the dollar, explains post-2022 moves. Written before any Stage 2 model was estimated |
| 3 Dec 2026 | Amendment 4 (Section 15): robustness checks A (lead-lag), B (central bank data sources), D (event study) | Parts B–C rest partly on same-quarter flows and WGC-estimated central bank data. Silver comparison considered and dropped (industrial demand makes it a poor control). Written before running |
| 3 Dec 2026 | Amendment 5 (Section 16): Stage 6 = scenario odds (6A, H7) and support/resistance/breakout signals (6B), with 2001–09 as the untouched confirmation sample; get_data.py adds GC=F and GLD from 2000 in separate files | H6 failed: unconditional forecasting does not beat the base rate; the useful forecasting question becomes "given a factor scenario" and "do price levels matter". 2010–26 technical results were seen before writing, hence the older confirmation sample |
| 4 Dec 2026 | Amendment 6 (Section 17): Stage 6C, test whether the 2022–26 rules are breaking down in 2026 (Chow at Jan 2026, recursive CUSUM, rolling coefficients, buyer indicators) | Gold fell ~28% from its Jan 2026 peak and the 2022 rules overpredicted 2026; one look disclosed. Written before running |
| 7 Dec 2026 | Amendment 7 (Section 18): running floor/ceiling and fingerprints of extreme moves; get_data.py adds key FRED factors from 2000 (`fred_*_long.csv`) | Design: record bounds that update, with factor fingerprints as a confirmatory signal. Records seen before writing are disclosed |
| 7 Dec 2026 | Amendment 8 (Section 19): Fed and CPI days, OLS on event days and Rigobon identification, per regime (H8) | Monthly data cannot show causality; event days can. Written before running |
| 7 Dec 2026 | Amendment 9 (Section 20): add Fed-policy and inflation factors (F14–F16) to the crash/rally fingerprint as a separate test; Fed-surprise scenario layer on the bounds; get_data.py adds FEDFUNDS, DFF, CPIAUCSL from 2000 | User: a Fed cut could offset crash signals. Written after Stage 7 results were seen (disclosed); Stage 7's result unchanged |
| 8 Dec 2026 | Amendment 10 (Section 21): Stage 9, Fed decision scenarios and gold, 2004–2026 (exploratory): scenario matrix, hiking/cutting cycles, Fed days and crashes, December 2026 scenarios | User: can rate hikes start a crash? Explore all Fed scenarios with data, papers and commentary. Written before running |
| 25 Dec 2026 | Amendment 11 (Section 22): December 2026 live test of the Stage 6A, 7 and 9 predictions saved on 7–8 Dec (Fed meeting of 9 Dec; December bounds, crash warning, scenario odds) | Predictions were saved before the 9 Dec meeting, so December is an honest out-of-sample check. Written before any December data was seen |
| 26 Dec 2026 | Amendment 12 (Section 23): Stage 11, India. H4 confirmed and specified; duty pass-through, return split and local demand signal added | H4 was only proposed. New RBI data to Apr 2026 and the May 2026 duty hike give a better test. Written before running; earlier looks disclosed |
| 26 Dec 2026 | Amendment 13 (Section 24): Stage 12, combined monthly forecast and live log (H9). Approved by the author | The study's product: range, crash chance, scenario odds and Fed line on one page. Written before running |
| 26 Dec 2026 | Stage 12 result applied by the pre-set rules: plain history (R0) for the range, crash score shown as a level, average of both rules for scenarios. Added after seeing the backtest: the live log also stores the volatility-scaled range (R2) as a silent comparison, because it came closest to passing | Keeps a fair future test of R2 without putting it on the page |
| 27 Dec 2026 | Amendment 14 (Section 25): Stage 13, final check. stage0 script fixed (variable renamed since); 2027 Fed dates added to manual_event_dates.csv (Fed release of 12 Nov 2026; the October 2027 meeting has no rate decision) | Small-sample error bars were too narrow for some claims. Post hoc |
| 27 Dec 2026 | Second review. Stage 9: surprises rounded to 0.1 bp before applying the 5 bp rule. H6 script limited to complete months. Five scripts and their results moved to side_paths/ (Stage 2D, 6B, 6C, 7 extension, dip analysis). H1, H4 and crash-score limits added to Stage 13. Section 9's zero-rate split and Granger tests were replaced by Section 14 and never run | Errors and overclaims found when reading the study as an outsider. No pass or fail changed |
