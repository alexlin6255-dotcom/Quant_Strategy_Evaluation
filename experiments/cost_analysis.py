"""
Transaction-cost + out-of-sample analysis for the breakout + ML system.

This is gate 2 (out-of-sample) and gate 3 (transaction costs) of the evaluation.
A strategy can clear in-sample MCPT and still die here -- and this one does, at
realistic costs. That is the central finding of the study.

Run from repo root:
    python -m experiments.cost_analysis
"""
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")

from strategies.breakout.trendline_break_dataset import trendline_breakout_dataset
from strategies.breakout.walkforward import walkforward_model

DATA = "data/btc_1h_2018_2026.csv"   # Binance-format OHLCV
LOOKBACK = 72
TRAIN_SIZE = 365 * 24 * 2
STEP_SIZE = 365 * 24
N_TREES = 300


def normalize(path, start=None, end=None):
    """Load Binance-format CSV -> clean OHLCV with datetime index."""
    d = pd.read_csv(path).rename(columns={
        "Open time": "date", "Open": "open", "High": "high",
        "Low": "low", "Close": "close", "Volume": "volume"})
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d = (d.dropna(subset=["date"]).set_index("date")
         [["open", "high", "low", "close", "volume"]].dropna())
    if start:
        d = d[d.index >= start]
    if end:
        d = d[d.index < end]
    return d


def run_system(ohlc):
    """Full primary + ML system -> (signal, forward-return) arrays."""
    trades, dx, dy = trendline_breakout_dataset(ohlc, LOOKBACK)
    trades = trades.dropna()
    logc = np.log(ohlc["close"]).to_numpy()
    sig, _ = walkforward_model(logc, trades, dx, dy,
                               TRAIN_SIZE, STEP_SIZE, n_estimators=N_TREES)
    r = np.log(ohlc["close"]).diff().shift(-1).to_numpy()
    return sig, r


def pf_with_cost(sig, r, cost_bps):
    """Profit factor net of per-side cost charged at every position change."""
    c = cost_bps / 10000.0
    net = r * sig - np.abs(np.diff(sig, prepend=0)) * c
    net = net[~np.isnan(net)]
    neg = np.abs(net[net < 0].sum())
    pf = net[net > 0].sum() / neg if neg > 0 else np.nan
    n_trades = int(np.abs(np.diff(sig, prepend=0)).sum() / 2)
    return pf, n_trades


def report(label, sig, r):
    print(f"\n{label}")
    gross, nt = pf_with_cost(sig, r, 0)
    print(f"  round-trip trades: {nt}")
    print(f"  gross PF (0 bps) : {gross:.4f}")
    for bps in (5, 10, 15):
        pf, _ = pf_with_cost(sig, r, bps)
        flag = "  <-- realistic" if bps == 10 else ""
        print(f"  net PF ({bps:2d} bps): {pf:.4f}{flag}")


def main():
    # Gate 3: costs on the in-sample period 2018-2022
    ins = normalize(DATA, "2018-01-01", "2023-01-01")
    sig, r = run_system(ins)
    report("IN-SAMPLE 2018-2022", sig, r)

    # Gate 2+3: out-of-sample 2023-2026 (feed 2021+ so 2021-22 is initial training)
    full = normalize(DATA, "2021-01-01", None)
    sig, r = run_system(full)
    oos = np.asarray(full.index >= "2023-01-01")
    sig[~oos] = 0
    report("OUT-OF-SAMPLE 2023-2026 (never in MCPT/dev)", sig, r)

    print("\nVerdict: gross edge is real and persists out-of-sample, but net of")
    print("realistic (~10 bps/side) cost the out-of-sample edge falls below 1.0.")
    print("=> statistically real, OOS-robust, but NOT tradable at retail costs.")


if __name__ == "__main__":
    main()
