"""
MCPT for the trendline-breakout primary on BTC.

Plugs the breakout strategy into the existing evaluation harness so we can ask the
only question that matters before building meta-labeling on top: does this primary
have an edge that survives permutation testing, or is it noise?

NOTE on the strategy tested here: this is the simple continuous-signal breakout
(trendline_breakout). It is long-only for the metric (we only credit sig==1), to
match the dataset version that feeds the meta-labeling. To test the *dataset*
version (ATR tp/sl + hold period) instead, swap `long_only_pf` for a metric built
on trendline_breakout_dataset trades.

COMPUTE: one backtest ≈ 1ms/bar (trendline fit per bar). Full data (~43k bars) ≈
19s/backtest. In-sample MCPT (grid × perms) on full data is hours — run overnight,
or use FAST settings (slice + fixed lookback) for a directional read.
"""
import numpy as np
import pandas as pd
import time

from evaluation.harness import get_permutation, in_sample_mcpt
from strategies.breakout.trendline_automation import fit_trendlines_single

# ---- config -----------------------------------------------------------------
DATA = "BTCUSDT3600.csv"
LOOKBACK_GRID = [48, 72, 96, 120]     # in-sample: re-optimized each permutation
N_PERMS = 200
FAST = True                            # True: 2-yr slice + single lookback (minutes)
FAST_BARS = 17500
FAST_LOOKBACK = 72


def breakout_signal(close: np.ndarray, lookback: int) -> np.ndarray:
    """Continuous +1/-1/hold breakout signal (lookahead-free: window excludes bar i)."""
    sig = np.zeros(len(close))
    for i in range(lookback, len(close)):
        w = close[i - lookback:i]
        s_coefs, r_coefs = fit_trendlines_single(w)
        r_val = r_coefs[1] + lookback * r_coefs[0]
        s_val = s_coefs[1] + lookback * s_coefs[0]
        if close[i] > r_val:
            sig[i] = 1.0
        elif close[i] < s_val:
            sig[i] = -1.0
        else:
            sig[i] = sig[i - 1]
    return sig


def long_only_pf(ohlc_df: pd.DataFrame, lookback: int) -> float:
    """Profit factor of the long-only breakout (signal acted on next bar)."""
    close = np.log(ohlc_df["close"].to_numpy())
    sig = breakout_signal(close, lookback)
    r = np.diff(close)                      # close-to-close log return
    pos = (sig[:-1] == 1).astype(float)     # long only, next-bar execution
    sr = pos * r
    neg = np.abs(sr[sr < 0].sum())
    return sr[sr > 0].sum() / neg if neg > 0 else np.nan


def load_btc(fast: bool):
    d = pd.read_csv(DATA).dropna()
    d["date"] = pd.to_datetime(d["date"])
    d = d.set_index("date")
    if fast:
        d = d.iloc[-FAST_BARS:]
    return d[["open", "high", "low", "close"]].copy()


def make_optimizer(grid):
    def opt(ohlc):
        ohlc = ohlc if not isinstance(ohlc, list) else ohlc[0]
        best_m, best_p = -np.inf, None
        for lb in grid:
            m = long_only_pf(ohlc, lb)
            if not np.isnan(m) and m > best_m:
                best_m, best_p = m, lb
        return best_m, best_p
    return opt


def main():
    ohlc = load_btc(FAST)
    print(f"bars: {len(ohlc)}  {ohlc.index.min()} -> {ohlc.index.max()}")
    grid = [FAST_LOOKBACK] if FAST else LOOKBACK_GRID
    n_perms = 30 if FAST else N_PERMS

    opt = make_optimizer(grid)
    t0 = time.time()
    res = in_sample_mcpt([ohlc], opt, n_perms=n_perms, seed=0)
    print(f"real PF {res['real_metric']:.3f} (lookback {res['real_param']})  "
          f"[{time.time()-t0:.0f}s]")
    print(f"noise mean {res['null_mean']:.3f}  p95 {res['null_p95']:.3f}  "
          f"p = {res['p_value']:.3f}")
    print("verdict:", "EDGE (p<.05)" if res["p_value"] < 0.05 else "~noise — no edge to build ML on")


if __name__ == "__main__":
    main()
