# Quantitative Strategy Evaluation Framework

A reproducible framework for testing whether systematic trading strategies have a
**real, falsifiable edge** — separating genuine signal from luck and overfitting,
the failure mode behind most retail quant work.

Built around **Monte Carlo Permutation Testing (MCPT)**, with meta-labeling,
walk-forward validation, and out-of-sample / transaction-cost gates. Three classic
strategies are run through it; one is taken through its full research life-cycle.

📄 **[Read the full research report →](REPORT.md)**

---

## Headline result

| Strategy | Market | Verdict |
|---|---|---|
| Cross-sectional momentum | 32-name US equities | No edge (p ≈ 0.37) |
| Cointegration pairs | 32-name US equities | No edge (p ≈ 0.47) |
| Trend-line breakout + ML | BTC/USDT 1h | Gross edge real (p = 0.020), **but not tradable after costs** |
| *Positive control (synthetic)* | *synthetic* | *Edge detected (p ≈ 0.005) — framework validated* |

The breakout system's gross edge was statistically significant **and** held
out-of-sample on unseen 2023–2026 data — but vanished under realistic transaction
costs. The honest conclusion: **a statistically real, out-of-sample-robust, but
economically non-tradable edge.**

## What's in here

```
.
├── evaluation/          # the framework (my original work)
│   ├── harness.py       #   shared metrics + bar-permutation + MCPT runner
│   └── meta_model.py    #   meta-labeling: purged/embargoed walk-forward CV
├── strategies/
│   ├── momentum.py      #   cross-sectional momentum (+ market-neutral variants)
│   ├── pairs.py         #   cointegration pairs mean-reversion
│   └── breakout/        #   trend-line breakout + ML  (adapted, see Attribution)
├── experiments/
│   ├── run_full_mcpt.py #   resumable 200-perm MCPT on the full breakout+ML system
│   ├── cost_analysis.py #   transaction-cost + out-of-sample gates
│   └── run.py           #   orchestrator for the equity strategies
├── results/             # permutation outputs (CSV)
├── REPORT.md            # full methodology + results write-up
└── requirements.txt
```

## Core ideas

- **Bar permutation** preserves each bar's return distribution and geometry while
  destroying the time-structure a technical strategy claims to exploit — giving a
  principled empirical null.
- **In-sample MCPT** re-runs the *entire parameter search* on each permutation, so
  the test captures selection / data-mining bias, not just chance.
- **Meta-labeling** treats ML as a *filter* on a primary signal, not a predictor
  of price — ML is an amplifier, not a signal generator.
- **Three gates**: in-sample MCPT → out-of-sample → transaction costs. Most
  strategies that clear the first die at the last.

## Quickstart

```bash
pip install -r requirements.txt

# Resumable full-system MCPT (~2.7h for 200 perms; crash-safe)
python -m experiments.run_full_mcpt --target 200
python -m experiments.run_full_mcpt --report     # print current p-value

# Cost + out-of-sample analysis
python -m experiments.cost_analysis
```

## Attribution

The **evaluation framework** (metrics + permutation harness, in-sample MCPT,
walk-forward tooling, cost/OOS layer, positive-control universe) is my original
work.

The **trend-line breakout + meta-labeling strategy** under `strategies/breakout/`
is adapted from [neurotrader's open-source educational project](https://www.youtube.com/watch?v=jCBnbQ1PUkE),
used here under its original license as a realistic primary to stress-test the
framework. See [`strategies/breakout/LICENSE`](strategies/breakout/LICENSE).

---

*Python · NumPy · pandas · scikit-learn*
