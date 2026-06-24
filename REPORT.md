# A Falsification Study of Systematic Trading Strategies

**Can simple systematic strategies extract a real, tradable edge from liquid markets?**
A reproducible evaluation framework built around Monte Carlo Permutation Testing,
applied to three strategy families — and one in depth, through its full research
life-cycle.

---

## TL;DR

I built a reusable framework to test whether a trading strategy has a *real,
falsifiable* edge — separating genuine signal from luck and overfitting. I then
put three classic strategy families through it:

| Strategy | Market | MCPT verdict |
|---|---|---|
| Cross-sectional momentum | 32-name US equity universe | **No edge** (p ≈ 0.37) |
| Cointegration pairs mean-reversion | 32-name US equity universe | **No edge** (p ≈ 0.47) |
| Trend-line breakout + ML meta-labeling | BTC/USDT 1h | **Gross edge is real** (p = 0.020) |

The breakout system was the only one to survive permutation testing on gross
returns — and it held up out-of-sample on data the test never saw. But once
**realistic transaction costs** were applied, the net edge disappeared. The final,
honest verdict: a **statistically real, out-of-sample-robust, but economically
non-tradable** edge.

The framework's validity was confirmed end-to-end with a **positive control**: on
synthetic data carrying a designed edge, it correctly fired (p ≈ 0.005). So the
negative results reflect weak strategies — not a broken test.

> The hardest discipline in quant research isn't building a winner. It's honestly
> recognising when you don't have one, and knowing exactly *why*.

---

## 1. Motivation

Most retail quant projects die the same way: a backtest looks great, gets traded,
and quietly loses money. The failure is almost never a coding bug — it's
**overfitting** and **selection bias** dressed up as alpha. A single historical
equity curve cannot tell you whether performance is signal or luck, because you
only ever see one realisation of history.

This project is built around the one question that actually matters before
risking capital: **is the performance distinguishable from what data-mining on
noise would produce?**

## 2. Methodology

### 2.1 Monte Carlo Permutation Testing (MCPT)

The core tool. The idea: construct an empirical null distribution by repeatedly
**permuting** the price series in a way that destroys exploitable time-structure
while preserving each bar's statistical properties, then re-running the strategy
on each permutation. If the real strategy beats almost all permutations, its
performance is unlikely to be a product of chance/overfitting.

**Bar permutation** decomposes each bar into log-relative components (gap,
high-open, low-open, close-open), shuffles the intrabar components as a welded
unit (preserving bar geometry, preventing impossible bars), shuffles gaps
separately (destroying gap-to-intraday coupling), then reconstructs the series.
This **preserves** the marginal return distribution, net drift, and bar geometry,
while **destroying** trend persistence, autocorrelation, and volatility
clustering — i.e. exactly the structure a technical strategy claims to exploit.

### 2.2 In-sample MCPT

The stronger variant. On each permutation, the **entire parameter search is
re-run**. This makes the null distribution capture not just luck, but the luck of
*the optimisation process itself* — directly quantifying selection / data-mining
bias. A fixed-parameter permutation test measures only chance; re-optimising per
permutation measures overfitting.

> Statistical note: a permutation test lets us **reject** (never "prove" or
> "disprove") the null hypothesis that performance is merely an artifact of
> data-mining on noise, at a chosen significance level. Rejection at p < 0.05
> means the real result exceeds all but ~5% of permutations.

### 2.3 Meta-labeling (the ML layer)

For the breakout system, a RandomForest meta-model acts as a **filter**, not a
signal generator: the primary strategy decides *where* a breakout occurs; the ML
model decides *whether that breakout is worth taking*, via a triple-barrier
(take-profit / stop-loss / hold-period) label. Training uses **purged, embargoed
walk-forward cross-validation** — the model only ever trains on trades that
*completely closed before* the current time, preventing lookahead from
overlapping labels.

> Mental model: **ML is an amplifier, not a signal generator.** If the primary
> has a real edge, ML can sharpen it; if the primary is noise, ML only amplifies
> luck.

### 2.4 The gates a strategy must pass

1. **In-sample MCPT** — is the edge distinguishable from data-mining on noise?
2. **Out-of-sample** — does it persist on data the test never saw?
3. **Transaction costs** — does net (not gross) performance survive realistic friction?

Most strategies that clear gate 1 die at gate 2 or 3. That is the whole point.

## 3. Results

### 3.1 Equities: momentum & pairs (both falsified)

Cross-sectional momentum (including risk-adjusted, 12-1, and market-neutral
variants) and cointegration pairs mean-reversion were tested on a 32-name
cross-sector US equity universe. Once market beta was removed, **neither was
statistically distinguishable from noise** (momentum p ≈ 0.37, pairs p ≈ 0.47).
This is consistent with decades of literature: simple technical strategies on
liquid, heavily-arbitraged markets have little extractable alpha after costs.

### 3.2 Positive control (framework validation)

To prove the framework can detect an edge when one exists, a synthetic universe
was generated with a *designed* mean-reverting structure. The framework correctly
identified it (p ≈ 0.005). **The test says "yes" when there is signal and "no"
when there isn't — it is calibrated, not pessimistic.**

### 3.3 Crypto: trend-line breakout + ML — the full life-cycle

This is the centerpiece: a strategy taken all the way through the research
life-cycle.

**Gross edge (in-sample, BTC/USDT 1h, 2018–2022).** Full system (primary + ML
meta-label) profit factor = **1.13**. Run through in-sample MCPT — re-running the
*entire pipeline* (breakout detection + RF retraining) on each permutation, with
volume permuted to match — across **200 permutations**:

```
real PF        : 1.134
null mean      : 0.997
null max       : 1.168
beaten by      : 3 / 200
p-value        : 0.020   ✅ edge survives (gross)
```

**Meta-model diagnostics.** Walk-forward out-of-sample AUC averaged **0.60**
(0.598 / 0.578 / 0.623 across windows) — modest but consistently above chance.
Feature importances were stable across windows, led by *max distance from the
trendline* and *ADX* (trend strength) — both consistent with a prior hypothesis
about what makes a breakout continue.

**Out-of-sample (2023–2026, never seen by the test).** The gross edge **held**:

| | 2018–2022 (in-sample) | 2023–2026 (out-of-sample) |
|---|---|---|
| Gross PF | 1.115 | **1.103** |

A real, generalising gross edge — uncommon for a simple technical strategy.

**Transaction costs (the decisive gate).** Applying per-side cost at each
position change:

| Cost (per side) | Net PF in-sample | Net PF out-of-sample |
|---|---|---|
| 0 bps (gross) | 1.115 | 1.103 |
| 5 bps | 1.069 | 1.035 |
| **10 bps (realistic)** | 1.027 | **0.973** ❌ |
| 15 bps | 0.986 | 0.917 |

At realistic retail crypto costs (~10 bps/side, taker fee + slippage on a
price-chasing breakout entry), the **out-of-sample net edge falls below 1.0** —
i.e. it loses money. It survives only under optimistic execution (≤5 bps/side).

### 3.4 Verdict

> **A statistically real, out-of-sample-robust, but economically non-tradable
> edge.** The gross alpha is genuine and generalises. But it is smaller than the
> friction required to harvest it. This is *why* simple strategies are
> "arbitraged away" — not because the edge is zero, but because it is smaller
> than costs.

## 4. What this demonstrates

The point was never "make money on BTC." It was to walk a strategy through its
**entire scientific life-cycle** — falsify, validate, confirm out-of-sample,
cost-test — and report the result honestly, including (especially) when the
answer is "no" or "not tradable." Recognising the distinction between **gross
alpha and net tradable alpha** is the line between a backtest enthusiast and a
quant researcher.

## 5. Attribution & scope

**My original work:** the evaluation framework — the shared metrics + permutation
harness, in-sample MCPT runner, walk-forward optimisation tooling, the
cost/out-of-sample testing layer, the positive-control universe, and the
integration of every strategy behind one interface.

**Applied as a test case (not my work):** the trend-line breakout + meta-labeling
strategy code is adapted from neurotrader's open-source educational project
([YouTube tutorial](https://www.youtube.com/watch?v=jCBnbQ1PUkE)), used here under
its original license as a realistic primary to stress-test the framework. The
momentum and pairs strategies are standard textbook constructions implemented for
this study.

## 6. Reproducibility

```bash
pip install -r requirements.txt

# Full-system MCPT on the breakout strategy (resumable, ~2.7h for 200 perms)
python -m experiments.run_full_mcpt --target 200
python -m experiments.run_full_mcpt --report      # current p-value

# Cost + out-of-sample analysis
python -m experiments.cost_analysis
```

All permutation results are written incrementally to `results/` and the runner is
crash-safe / resumable.

---

*Tools: Python, NumPy, pandas, scikit-learn, matplotlib.*
