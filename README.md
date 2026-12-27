# What moves the gold price, and did that change?

**If gold still followed the rules it followed from 2010 to 2021, I estimate it would be around $1,200 an ounce. In October 2026 it averaged $4,105.** This project looks at what changed, what explains gold now, and what still cannot be predicted.

<img src="charts/gold_old_rules.png" width="720" alt="Gold price against what US real yields and the dollar implied, 2010 to 2026">

## Short answer

- **The textbook answer worked for years.** Gold moves against US real yields (interest rates after inflation) and the dollar. From 2010 to 2019, in months when both fell, gold rose 81% of the time.
- **Around the end of 2021 the rules changed.** Real yields rose sharply, which should have pushed gold down. It more than doubled.
- **Who is buying now explains more than rates do.** Since 2022, yields and the dollar explain 29% of gold's quarterly moves. Adding the main buyers raises that to 87% (78% after adjusting for the number of variables).
- **Explaining is not predicting.** Nothing I tried forecast gold's direction three months ahead.

## 1. The old rules

A one-point rise in the US 10-year real yield went with a fall of about 14% in gold before 2022. Real yields and the dollar were the only drivers that kept showing up, out of 12 candidates and later a wider search. Tested on 2020 to 2026, the real yield alone got gold's direction right in 76% of months, but it was poor at the size of the move.

## 2. The break

A test that searches every possible date finds one break between November 2021 and January 2022 in all four versions of the model. A stricter test (BIC) finds it in only one of the four, so the evidence is strong but not unanimous. After the break, gold rose about 1.7% a month beyond what real yields explain, up from about 0.1%.

The $1,200 estimate runs the 2010 to 2021 relationship forward from the actual price in December 2021. Seven other ways of doing it give $1,106 to $1,268. Allowing for gold's normal ups and downs, the 90% range is about $790 to $1,690.

## 3. The buyers

<img src="charts/who_is_buying.png" width="720" alt="Share of gold's quarterly moves explained, with and without buyers">

Central banks doubled their buying, from about 127 tonnes a quarter (2011 to 2021) to 250 (2022 onwards). Together with ETFs, bar and coin buyers and jewellery demand, this lines up closely with gold's moves.

Three cautions. There are only 19 quarters since 2022. On quarters left out of the model, the share explained is 59%, against 17% for yields and the dollar alone. And buyers and price move together, so this does not prove that buyers caused the rise.

## 4. Rates still matter on the day

On Fed and inflation days, a 0.10 point jump in real yields takes gold down by about 1% the same day. That was true before 2022 and is still true. What weakened is the link over a whole month.

## 5. India

Gold in India costs the world price, times the rupee, plus import duty. Each point of duty adds about 0.96 points to the local price. From December 2009 to April 2026, gold in rupees rose 8.7 times: 4.2 times from the world price and 2.0 times from the weaker rupee, with duty changes adding a little.

## 6. What did and did not hold up

I wrote down the hypotheses and how I would judge them before running each test ([docs/preregistration.md](docs/preregistration.md)). The plan and everything else were uploaded together on 27 December 2026, so the earlier dates in it are my own record. At the end I tried to break my own results with harder tests ([outputs/stage13/checks.csv](outputs/stage13/checks.csv)).

| | Hypothesis | Result |
|---|---|---|
| H1 | A few factors explain gold on data the model has not seen | Weak pass: direction yes, size no |
| H2 | The rules changed over time | Pass |
| H3 | The effects have the sign economics expects | Pass |
| H4 | India-specific factors explain India's price gap | Pass, almost entirely import duty |
| H5 | Buyers changed how they react to price after 2022 | Passed at first, mostly failed the harder tests |
| H6 | Buyer behaviour predicts gold three months ahead | **Fail** |
| H7 | Given what yields and the dollar do, the odds for gold are right | Pass: direction right about 8 times in 10 |
| H8 | Rates move gold, but less so after 2022 | **Fail**: they move it on the day as much as before |
| H9 | A combined forecast beats gold's own history | **Fail** |

Also tried and dropped: support and resistance levels, a "new regime" in 2026, and Fed policy as a crash warning. They are in [side_paths](side_paths).

## 7. Live test

On 7 December 2026, using data to the end of November, I saved a 90% range for gold at the end of December: **$3,429 to $3,997** ([saved predictions](outputs/saved_predictions_dec2026)). I will add the result in January, right or wrong.

## Limits

- Economic data are today's revised figures, not what was known at the time.
- Central bank buying includes World Gold Council estimates of purchases that are not officially reported.
- Many questions were tested, so one or two weak passes could be luck.
- The reasons given for unusual months are my own reading of the news.

## Where to find things

| Folder | What is in it |
|---|---|
| [outputs/claims_table.csv](outputs/claims_table.csv) | Every key number, read straight from the results |
| [docs](docs) | The plan written before each test, and the list of variables |
| [src](src) | The code, numbered in the order it was built |
| [outputs](outputs) | Results for each step: `stage2a` the break, `stage2b` the buyers, `stage6a` what-if odds, `stage8` Fed days, `stage11` India, `stage12` forecasting, `stage13` the final checks |
| [side_paths](side_paths) | Ideas that were tested and dropped |

## Run it yourself

```
pip install -r requirements.txt
python get_data.py
python src/build_dataset.py
```

Some files need a manual download first: see [data/README.md](data/README.md). Then run the scripts in `src` in this order: stage0, 1, 1b (`avg`, `end`), 1c (`avg`, `end`), 2a (needs R with `strucchange` and `sandwich`), 2b, 2c, 2_checks, 6a, 7, 8, 9, 10 (`part1`), 11, 12_backtest, 13, claims_table, post_chart. Stages 3 to 5 of the first plan were merged into stages 2 and 11, which is why the numbers jump. Only summary results are published here, not the data behind them.

## Sources and credits

World Bank, Federal Reserve (FRED), World Gold Council and Metals Focus, Reserve Bank of India, CFTC, Yahoo Finance, and the Caldara and Iacoviello risk indices. All calculations are mine. I used Claude, an AI assistant, to help write and check the code and text.

Personal project by Hardik Gupta. My own views, not investment advice.
