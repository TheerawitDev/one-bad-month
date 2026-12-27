# One Bad Month

How much could a mix of stocks and bonds lose next month, if it turns out to be one of the worst 1 in 20?

The usual answer is the 5th percentile of all past months. This project tests that answer over 322 months (January 2000 to October 2026) and compares it with a machine-learning model that also looks at how rough markets are now.

**[Open the tool](https://theerawitdev.github.io/one-bad-month/)**

[![The tool, open on October 2008](figures/tool.png)](https://theerawitdev.github.io/one-bad-month/)

October 2008 is an example we chose: the month when the usual answer missed by most for 60% stocks. The results below count every month.

![How often losses were worse than stated](figures/surprises.png)

**Result.** After rough markets, losses were worse than the usual answer in 15.8% of months, about 1 in 6 instead of 1 in 20. For the model it was 7.0%. The gap of 8.8 points has a 95% interval of 4.1 to 12.3.

**What is not shown.** The model's average forecast score is 5.9% better, but the 95% interval runs from 4.1% worse to 18.0% better. The data do not prove that the model is better overall. The clear gain is after rough markets.

## Use it

Open the link above, or download the repository and open **`web/one_bad_month.html`**. Nothing to install, works offline. Choose a mix, an amount and a month: the page gives both answers and what then happened.

To rebuild everything (Python 3.11+, about one minute, downloads two public files):

```
pip install -r requirements.txt
python run_all.py
```

## Who it is for

Someone with savings in a simple stock and bond mix who wants to know what a bad month looks like before it comes. The page answers in money as well as per cent.

## Data

| Source | Used for |
|---|---|
| [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), US daily market return and bill rate from 1926 | stocks |
| [FRED, series DGS10](https://fred.stlouisfed.org/series/DGS10), 10-year US Treasury yield from 1962 | bonds: daily return of a 10-year par bond, repriced from the change in yield |

Raw files are downloaded by `src/build_data.py` and not redistributed. `data/months.csv` holds the month-end table derived from them, for 11 mixes from 0% to 100% stocks. There are no personal data.

## Method

1. **Size of swings.** Ridge regression predicts the log of next month's volatility from the volatility of the last 5, 21, 63 and 252 days, downside volatility, the fall from the one-year high and the last month's return.
2. **Shape of the bad tail.** Returns are divided by that forecast. Gradient-boosted trees with a quantile loss then predict the 5th percentile of the result.
3. **Refit each January** on all earlier months and all mixes together. The last outcome used is December's.

**Choosing the method.** Six candidates were compared on data before 2000 only, with a rule written in `src/01_choose.py`. The gradient-boosted model won and was frozen. The test period was then scored once.

## Evaluation, January 2000 to October 2026

Score: quantile (pinball) loss, in units of each mix's own volatility; lower is better. Intervals: block bootstrap over months, 12-month blocks.

| Method | Score | Better than usual answer | Worse than stated, all months (target 5%) | After rough markets |
|---|---|---|---|---|
| Usual answer: all past months | 10.75 | | 6.0% | 15.8% |
| Last five years | 11.59 | −7.8% | 7.3% | 15.2% |
| RiskMetrics volatility, normal curve | 9.79 | 8.9% (−2.8 to 24.1) | 3.9% | 2.7% |
| Volatility regression only | 9.77 | 9.1% (−2.3 to 24.5) | 3.7% | 4.5% |
| **Gradient boosting (chosen before the test)** | 10.12 | 5.9% (−4.1 to 18.0) | 4.9% | 7.0% |
| Average of first and chosen | 10.00 | 7.0% (0.4 to 15.6) | 4.5% | 8.4% |

Two simpler methods scored slightly better than the chosen one in the test. We report this and keep the original choice, because switching afterwards would make the test meaningless. On this evidence, reacting to current volatility matters more than using boosted trees.

*Rough* means volatility over the last 21 days above 1.5 times its past median for that mix; *calm* means below two thirds.

## Checks (`src/03_checks.py`)

- **No look-ahead.** All data after June 2003, September 2008, February 2020 and August 2022 were deleted in turn and everything was rebuilt. The forecasts for those dates did not change (largest difference 2e-9).
- **Definition of rough.** With cut-offs of 1.25 and 2.0 instead of 1.5, the usual answer failed in 11.3% and 17.8% of months and the model in 5.3% and 6.0%.
- **Two halves.** The model's score was 9.1% better in 2000–2012 and 2.7% better in 2013–2026. In the second half its losses were worse than stated in 6.5% of months, against 6.0% for the usual answer.

## Limits and risks

- **The limit is not a worst case.** It should be broken about once in 20 months, and it does not say by how much. In October 2008 the model said −8.5% for 60% stocks and the loss was −10.5%.
- **Shocks out of a quiet market are missed.** The model reacts to turbulence that has started. It cannot foresee it.
- **US data only.** Other markets, single shares, funds and crypto can behave very differently.
- **Costs are left out.** Returns assume daily rebalancing with no fees, tax or trading costs. Real results would be lower.
- **Bond returns are approximate**, built from yields and not from traded prices.
- **The 11 mixes are not 11 independent tests.** They share the same months, so the bootstrap resamples months.
- **One month and 1 in 20 only.** Longer periods were not tested.

Before relying on any such figure, check what your own fund holds, its fees and its own record. This is an educational demonstration, not investment advice, and nothing here promises a return.

## Credits

Data: Kenneth R. French; Federal Reserve Bank of St. Louis (FRED), Board of Governors H.15 release. Libraries: NumPy, SciPy, pandas, scikit-learn, Matplotlib. The RiskMetrics method is from J.P. Morgan (1996).

An AI assistant (Claude, by Anthropic) was used extensively: for choosing the question, writing the code, running the tests and drafting the text.
