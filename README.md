# Cointegration Pairs Trading in Crypto: An Out-of-Sample Test

**Research question:** Can cointegration-based pairs trading identify persistent mean-reverting relationships between cryptocurrency prices and generate positive risk-adjusted returns out of sample, after transaction costs?

## Main result

**On hourly Binance spot data (15 USDT pairs, Jan 2022 – Dec 2025), no pair passed the prespecified cointegration test in the development period.**

| | |
|---|---|
| Pairs tested | 105 (all pairs among 15 assets) |
| Smallest raw Engle-Granger p-value | 0.057 (ADAUSDT–DOTUSDT) |
| Pairs rejecting "no cointegration" after Holm correction (5% FWER) | 0 |
| Estimated spread half-lives | roughly 500 to more than 4,000 hours (allowed range: 4–336 h) |

Because no pair qualified, the strategy was never traded: the frozen out-of-sample test, cost stress tests and regime analysis did not run. This is the reported result, and the selection standard was not relaxed afterwards. **The after-cost part of the research question was therefore not tested.** The accurate conclusion is "no tradable candidate was found in this sample", not "the strategy loses money after costs".

**Positive control.** The same pipeline was run on synthetic data with cointegrated pairs deliberately planted. It recovered two of the three planted pairs (BTC–ETH, ADA–SOL) plus one indirectly related pair (ETH–SOL), and produced a full set of tables and figures. This shows the pipeline can detect cointegration when it exists, so the null on real data is not simply a failure of the code. Results on synthetic data are unrealistically good by construction and say nothing about real markets.

## Method

1. **Data.** Binance public historical spot klines (1h), 15 USDT pairs: BTC, ETH, BNB, XRP, ADA, SOL, DOGE, LTC, LINK, DOT, AVAX, BCH, ATOM, TRX, ETC. UTC hourly calendar, completed candles only. Missing hours stay missing (no interpolation or forward-fill); signals are suspended when either asset is missing. Each asset had 35,063 of 35,064 expected hourly bars.
2. **Chronological split, never shuffled.** First 60% development (2022-01-01 to 2024-05-26), of which the last 40% is a validation segment (from 2023-06-10) used only for the sensitivity grid. The final 40% (2024-05-26 to 2025-12-31) is reserved as an untouched test set.
3. **Pair selection (development data only).** For each pair, OLS on log prices: ln(P_X) = α + β ln(P_Y) + ε. The spread is the residual. Cointegration is tested with the residual-based Engle-Granger test (`statsmodels.tsa.stattools.coint`). Holm correction at 5% family-wise error across all 105 tests. Further filters: β in [0.2, 5], β stable across training halves, AR(1) half-life in [4, 336] hours. The regression direction is fixed in advance (alphabetically first asset is X).
4. **Signals.** Causal z-score using the mean and standard deviation of the previous L = 168 completed spreads (current bar excluded). Enter at |z| ≥ 2, exit at |z| < 0.5, stop at |z| > 3.5, maximum hold 336 hours. Orders fill at the next candle's open.
5. **Sizing and risk.** Gross notional G per pair split as N_X = G/(1+|β|), N_Y = |β|·N_X, with fixed coin quantities until exit. Limits: 20% of equity per pair, 30% per asset, 100% gross, 20% drawdown halt. Orders that would breach a limit are rejected, not scaled.
6. **Costs.** 5 bps fee plus 5 bps slippage per execution per leg (illustrative, not Binance's fee schedule), plus 10% annual borrow cost on shorts. Stress tests at 5/10/20 bps and a break-even search.
7. **Validation design.** Frozen-model test on the final test period, a walk-forward variant (180-day train, 30-day trade, pairs re-selected each window using only past data), a sensitivity grid on the validation segment only, one-bar execution delay, second-leg failure stress, and descriptive volatility/trend regimes.

Instrument model: a hypothetical **spot long/short simulation** (borrow assumed available at a flat rate, short proceeds locked as collateral). It is not an executable futures strategy.

<!--
## Exploratory follow-up (post hoc)

After the prespecified test returned no pairs, I added a separate walk-forward analysis on the **development period only**, to ask whether re-selecting pairs every 30 days finds anything the full-period selection missed. It was chosen *after* seeing the null, so it is exploratory and not confirmatory. The final test period remains untouched.

```bash
python3 -m src.Exploratory     # writes to results/exploratory/
```

Note that Holm controls false positives within each 30-day window, not across windows, so about 5% of windows would show a pair by chance even if no true pairs exist. `summary.json` reports the number of windows with pairs next to that chance expectation.
-->

## Reproducing the results

Requires Python 3.9+, internet access for the data download, and the packages in `requirements.txt`.

<!--
Line removed from the code block below, put back to restore:
python3 -m src.Exploratory         # optional post hoc walk-forward (development period)
-->

```bash
pip install -r requirements.txt

python3 -m src.Cli download        # raw files to data/raw (immutable), provenance in data/manifest.csv
python3 -m src.Cli process         # cleaned dataset, data_quality.csv, exclusion_log.csv
python3 -m pytest -q               # accounting, timing and risk tests
python3 -m src.Cli run             # tables and figures to results/

# offline pipeline check on SYNTHETIC data (clearly labelled, writes to results_synthetic/)
python3 -m src.Cli synthetic
python3 -m src.Cli run --synthetic
```

`run` takes roughly 30–60 minutes and prints nothing until it finishes. Raw data are not redistributed: rebuild them with the commands above and check Binance's data terms before sharing.

## Project structure

<!--
Line removed from the listing below, put back to restore (after Pipeline.py):
  Exploratory.py            post hoc walk-forward on the development period
-->

```
config/baseline.yaml        every rule, window, cost and limit
src/
  Config.py                 configuration and parameters
  DataLoader.py             download and cleaning (no fill)
  Cointegration.py          OLS hedge ratio, Engle-Granger, Holm, pair selection
  Signals.py                causal z-score, rules, position sizing
  Risk.py                   exposure and collateral limits
  Backtest.py               accounting engine, fills, trade ledger
  Metrics.py                performance, gross vs net, bootstrap, break-even
  Validation.py             chronological split, frozen test, walk-forward
  Robustness.py             sensitivity grid, cost/delay/leg-failure stress
  Regimes.py                regime labels and rolling diagnostics
  Plots.py                  figures
  Pipeline.py               end-to-end run
  Synthetic.py              synthetic data for pipeline testing
  LiveFeed.py               paper-trading adapter (not yet run live)
  Cli.py                    command-line entry point
tests/                      hand-checked accounting and timing tests
results/                    tables, figures, run_manifest.json
```

Outputs include `results/tables/pair_selection_development.csv` (every test with raw and Holm p-values, half-life, beta stability and the reason each pair was rejected), `results/results_summary.md`, and `results/run_manifest.json` (config hash, package versions, input file hashes).

## Limitations

- **One sample.** One exchange, one frequency (hourly), one period. A null here does not show that cointegration never works in crypto.
- **Survivorship bias.** The universe was chosen from today's large-cap coins, so it is not a point-in-time universe.
- **Hourly bars** hide intrabar moves and stop-level gaps. Fills are idealised (atomic two-leg fills by default; a failed-second-leg stress test is included).
- **Spot-with-borrow idealisation.** Real shorting involves borrow availability and changing rates; perpetual futures would add funding costs.
- **Test power.** Engle-Granger tests have limited power, especially for slowly mean-reverting spreads. A failure to reject is not proof that no relationship exists.
<!-- - **Exploratory results** (above) are post hoc and must not be read as confirmed findings. -->
- **Live paper trading** is implemented but has not been run against the live Binance stream.

## Disclaimer

Research and educational use only. Nothing here is investment advice, and the asset list is a research universe, not a set of recommendations.
