"""
Automated, resumable MCPT for the full breakout + ML meta-labeling system.

Tests the WHOLE pipeline as a black box: on each permutation it re-runs
trendline_breakout_dataset -> walk-forward RF training -> meta-label filter,
and records the resulting profit factor. The real PF is compared against this
null distribution.

WHY RESUMABLE: ~49s/run x 200 perms ~= 2.7 hours. Results are written to
null_results.csv (seed,pf) after every single run, so if it crashes or you
Ctrl-C, just run it again and it picks up where it left off.

USAGE:
    python3 run_full_mcpt.py                # run toward TARGET perms
    python3 run_full_mcpt.py --target 200   # set target
    python3 run_full_mcpt.py --report       # just print current p-value, no runs

Honest caveats live in the printout: in-sample significance != live tradability,
and this is the 4th strategy tested (selection-bias shadow). p<0.05 here is a
"promising lead", not a validated edge.
"""
import numpy as np
import pandas as pd
import time, sys, os, warnings
warnings.filterwarnings("ignore")

from strategies.breakout.trendline_break_dataset import trendline_breakout_dataset
from sklearn.ensemble import RandomForestClassifier
from evaluation.harness import get_permutation

# ---- config -----------------------------------------------------------------
DATA = "data/btc_1h_2018_2026.csv"
RESULTS = "results/null_results.csv"
LOOKBACK = 72
TRAIN_SIZE = 365 * 24 * 2
STEP_SIZE = 365 * 24
N_TREES = 300                  # 300 ~= 1000 here; 3x faster, same verdict
TARGET = 200


def walkforward_fast(close, trades, dx, dy, train_size, step_size, n_est=N_TREES):
    signal = np.zeros(len(close))
    next_train = train_size; trade_i = 0
    in_trade = False; tp = sl = hp = None; model = None
    for i in range(len(close)):
        if i == next_train:
            s = i - train_size
            idx = trades[(trades["entry_i"] > s) & (trades["exit_i"] < i)].index
            if len(np.unique(dy.loc[idx])) > 1:
                model = RandomForestClassifier(
                    n_estimators=n_est, max_depth=3, random_state=69420
                ).fit(dx.loc[idx].to_numpy(), dy.loc[idx].to_numpy())
            next_train += step_size
        if in_trade:
            if close[i] >= tp or close[i] <= sl or i >= hp:
                signal[i] = 0; in_trade = False
            else:
                signal[i] = signal[i - 1]
        if trade_i < len(trades) and i == trades["entry_i"].iloc[trade_i]:
            if model is not None:
                p = model.predict_proba(
                    dx.iloc[trade_i].to_numpy().reshape(1, -1)
                )[0][1]
                if p > 0.5:
                    signal[i] = 1; in_trade = True
                    tr = trades.iloc[trade_i]
                    tp, sl, hp = tr["tp"], tr["sl"], tr["hp_i"]
            trade_i += 1
    return signal


def full_pf(ohlc):
    trades, dx, dy = trendline_breakout_dataset(ohlc, LOOKBACK)
    trades = trades.dropna()
    if len(trades) < 50:
        return np.nan
    logc = np.log(ohlc["close"]).to_numpy()
    sig = walkforward_fast(logc, trades, dx, dy, TRAIN_SIZE, STEP_SIZE)
    r = np.log(ohlc["close"]).diff().shift(-1).to_numpy()
    sr = (r * sig); sr = sr[~np.isnan(sr)]
    neg = np.abs(sr[sr < 0].sum())
    return sr[sr > 0].sum() / neg if neg > 0 else np.nan


def load_data(start="2018-01-01", end="2023-01-01"):
    """Load Binance-format OHLCV. In-sample window matches the MCPT study."""
    d = pd.read_csv(DATA).rename(columns={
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


def get_real_pf(ohlc):
    """Cache the real PF in the results file header line."""
    if os.path.exists(RESULTS):
        with open(RESULTS) as f:
            first = f.readline().strip()
        if first.startswith("#real_pf"):
            return float(first.split(",")[1])
    real = full_pf(ohlc)
    lines = []
    if os.path.exists(RESULTS):
        with open(RESULTS) as f:
            lines = [l for l in f if not l.startswith("#real_pf")]
    with open(RESULTS, "w") as f:
        f.write(f"#real_pf,{real}\n")
        f.writelines(lines)
    return real


def done_seeds():
    seeds = set()
    if os.path.exists(RESULTS):
        with open(RESULTS) as f:
            for l in f:
                if l.startswith("#") or not l.strip():
                    continue
                seeds.add(int(l.split(",")[0]))
    return seeds


def report():
    real = None; pfs = []
    with open(RESULTS) as f:
        for l in f:
            if l.startswith("#real_pf"):
                real = float(l.split(",")[1])
            elif l.strip():
                pf = float(l.split(",")[1])
                if not np.isnan(pf):
                    pfs.append(pf)
    pfs = np.array(pfs)
    beat = int(np.sum(pfs >= real))
    p = (beat + 1) / (len(pfs) + 1)
    print(f"\n{'='*50}")
    print(f"  real PF      : {real:.4f}")
    print(f"  permutations : {len(pfs)}")
    print(f"  null mean    : {pfs.mean():.4f}")
    print(f"  null max     : {pfs.max():.4f}")
    print(f"  null p95     : {np.percentile(pfs, 95):.4f}")
    print(f"  beaten by    : {beat}/{len(pfs)}")
    print(f"  p-value      : {p:.4f}   (floor at this N: {1/(len(pfs)+1):.4f})")
    print(f"  verdict      : {'EDGE survives (p<0.05)' if p < 0.05 else '~noise'}")
    print(f"{'='*50}")
    print("  REMEMBER: in-sample significance != live tradability.")
    print("  Costs, capacity, regime-robustness still untested. 4th strategy")
    print("  tested -> discount for selection bias. Promising lead, not proven.")


def main():
    if "--report" in sys.argv:
        report(); return
    target = TARGET
    if "--target" in sys.argv:
        target = int(sys.argv[sys.argv.index("--target") + 1])

    ohlc = load_data()
    vol = ohlc["volume"].to_numpy()
    real = get_real_pf(ohlc)
    done = done_seeds()
    print(f"real PF {real:.4f} | already done {len(done)} perms | target {target}")

    todo = [s for s in range(1, target + 1) if s not in done]
    if not todo:
        print("target already reached."); report(); return

    t0 = time.time()
    for n, seed in enumerate(todo, 1):
        perm = get_permutation(ohlc[["open", "high", "low", "close"]], seed=seed)
        rng = np.random.default_rng(seed)
        perm["volume"] = rng.permutation(vol)
        pf = full_pf(perm)
        with open(RESULTS, "a") as f:
            f.write(f"{seed},{pf}\n")
        elapsed = time.time() - t0
        eta = elapsed / n * (len(todo) - n)
        print(f"  [{len(done)+n}/{target}] seed {seed}: PF {pf:.3f} "
              f"| {elapsed:.0f}s elapsed, ETA {eta/60:.0f}min")
    report()


if __name__ == "__main__":
    main()
