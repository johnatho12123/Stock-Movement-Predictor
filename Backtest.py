"""
Backtester for Stock Direction Predictor
=========================================
Imports functions directly from stock_predictor.py and runs a
walk-forward simulation over historical data.

How it works:
  - Downloads a longer history than the predictor normally uses
  - Slides a window forward one step at a time
  - At each step, generates a prediction using the same logic as
    stock_predictor.py (Shannon Entropy + Monte Carlo + Technicals + Fundamentals)
  - Records whether the prediction was correct vs the ACTUAL next move
  - Simulates a simple long/short strategy based on the signal
  - Plots full performance: equity curve, drawdown, trade log,
    confusion matrix, rolling accuracy, and signal distribution

Usage:
  Make sure stock_predictor.py is in the same folder, then run:
      python backtester.py
"""

import os
import sys
import subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import yfinance as yf
import warnings
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
#  Import everything from the predictor
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from index1 import (
    TIMEFRAMES,
    compute_rsi,
    compute_ema,
    compute_macd,
    compute_bollinger,
    compute_vwap,
    technical_score,
    technical_probability,
    compute_shannon_entropy,
    entropy_confidence,
    monte_carlo,
    mc_probability,
    fundamental_score,
    fundamental_probability,
    combined_prediction,
)

# ---------------------------------------------------------------------------
#  Colour palette (matches predictor)
# ---------------------------------------------------------------------------
DARK  = "#0d1117"
MID   = "#161b22"
GRID  = "#21262d"
TEXT  = "#e6edf3"
DIM   = "#8b949e"
GREEN = "#3fb950"
RED   = "#f85149"
BLUE  = "#58a6ff"
GOLD  = "#d29922"
PURP  = "#bc8cff"
ORANGE= "#e3b341"


# =============================================================================
#  BACKTEST CONFIGURATION  (longer lookback periods for backtesting)
# =============================================================================

BT_CONFIG = {
    "1": {   # Scalping  -> use daily bars for backtest (1-min not available >7 days)
        "bt_interval":    "1d",
        "bt_period":      "2y",
        "min_warmup":     30,
        "step":           1,
        "horizon":        1,
        "pred_cfg_key":   "1",
        "horizon_label":  "Next-Bar Direction",
    },
    "2": {   # Day Trading -> 1-hr bars, 6-month history
        "bt_interval":    "1h",
        "bt_period":      "6mo",
        "min_warmup":     50,
        "step":           1,
        "horizon":        1,
        "pred_cfg_key":   "2",
        "horizon_label":  "Next-Bar Direction",
    },
    "3": {   # Swing Trading -> daily bars, 3-year history
        "bt_interval":    "1d",
        "bt_period":      "3y",
        "min_warmup":     60,
        "step":           1,
        "horizon":        5,    # predict 5 bars ahead
        "pred_cfg_key":   "3",
        "horizon_label":  "5-Bar Direction",
    },
    "4": {   # Long-Term -> daily bars, 5-year history
        "bt_interval":    "1d",
        "bt_period":      "5y",
        "min_warmup":     120,
        "step":           5,    # predict every 5 days
        "horizon":        21,   # predict 21 bars ahead (~1 month)
        "pred_cfg_key":   "4",
        "horizon_label":  "21-Bar Direction",
    },
}

#  DATA FETCH FOR BACKTEST


def fetch_bt_data(ticker, bt_cfg):
    stock = yf.Ticker(ticker)
    hist  = stock.history(period=bt_cfg["bt_period"], interval=bt_cfg["bt_interval"])
    if hist.empty:
        raise ValueError(f"No backtest data for '{ticker}'.")
    hist = hist.dropna(subset=["Close"])
    return stock, hist

#  SINGLE-BAR PREDICTION  (predictor logic applied to a hist slice)

def predict_single(hist_slice, stock, cfg, n_mc=200):
    """
    Run the predictor on hist_slice and return:
      direction ("UP" / "DOWN"), combined_prob, tech_score, mc_prob
    Uses fewer MC sims (200) for speed during backtesting.
    """
    close   = hist_slice["Close"].values
    log_ret = np.diff(np.log(close + 1e-12))
    if len(log_ret) < 5:
        return "UP", 0.5, 0.0, 0.5

    mu_ann  = log_ret.mean() * cfg["annualise"]
    sig_ann = log_ret.std()  * np.sqrt(cfg["annualise"])

    entropy  = compute_shannon_entropy(log_ret)
    max_ent  = np.log2(20)
    ent_conf = entropy_confidence(entropy, max_ent)

    try:
        tech_s, _, _ = technical_score(hist_slice, cfg)
    except Exception:
        tech_s = 0.0
    tech_prob = technical_probability(tech_s)

    last_price = close[-1]
    paths      = monte_carlo(last_price, mu_ann, sig_ann,
                             cfg["forecast_bars"], cfg["dt_fraction"], n_mc)
    mc_prob_up, _ = mc_probability(paths, last_price)

    try:
        fund_s, _ = fundamental_score(stock)
    except Exception:
        fund_s = 0
    fund_prob = fundamental_probability(fund_s)

    combined_prob, direction = combined_prediction(
        mc_prob_up, ent_conf, tech_prob, fund_prob, cfg)

    return direction, combined_prob, tech_s, mc_prob_up

#  WALK-FORWARD BACKTEST ENGINE
def run_backtest(ticker, tf_key, initial_capital=10000.0, n_mc=200,
                 prob_threshold=0.55):
    """
    Walk-forward backtest.

    Parameters
    ----------
    ticker           : stock symbol
    tf_key           : "1" | "2" | "3" | "4"
    initial_capital  : starting portfolio value
    n_mc             : number of MC simulations per step (lower = faster)
    prob_threshold   : minimum combined_prob to enter a trade (default 0.55)

    Returns
    -------
    results dict with all trade-level and portfolio-level data
    """
    bt_cfg   = BT_CONFIG[tf_key]
    pred_cfg = TIMEFRAMES[bt_cfg["pred_cfg_key"]]

    print(f"\n  Fetching backtest data ({bt_cfg['bt_interval']} bars, "
          f"{bt_cfg['bt_period']})...")
    stock, hist = fetch_bt_data(ticker, bt_cfg)

    close_arr = hist["Close"].values
    dates_arr = hist.index
    n         = len(close_arr)
    warmup    = bt_cfg["min_warmup"]
    step      = bt_cfg["step"]
    horizon   = bt_cfg["horizon"]

    print(f"  Total bars   : {n}")
    print(f"  Warmup bars  : {warmup}")
    print(f"  Horizon      : {horizon} bar(s)")
    print(f"  Step         : {step} bar(s)")
    print(f"  Prob thresh  : {prob_threshold*100:.0f}%")
    print(f"  Running walk-forward predictions...")

    records = []   # one dict per prediction step

    indices = range(warmup, n - horizon, step)
    total   = len(indices)

    for count, i in enumerate(indices):
        if count % max(1, total // 20) == 0:
            pct = count / total * 100
            print(f"    {pct:5.1f}%  ({count}/{total})", end="\r")

        hist_slice = hist.iloc[:i]

        direction, combined_prob, tech_s, mc_prob = predict_single(
            hist_slice, stock, pred_cfg, n_mc=n_mc)

        # Actual outcome
        price_now  = close_arr[i]
        price_then = close_arr[i + horizon]
        actual_ret = (price_then - price_now) / (price_now + 1e-12)
        actual_dir = "UP" if price_then > price_now else "DOWN"

        correct = (direction == actual_dir)

        records.append({
            "date":          dates_arr[i],
            "price_entry":   price_now,
            "price_exit":    price_then,
            "pred_dir":      direction,
            "actual_dir":    actual_dir,
            "combined_prob": combined_prob,
            "tech_score":    tech_s,
            "mc_prob":       mc_prob,
            "actual_ret":    actual_ret,
            "correct":       correct,
        })

    print(f"    100.0%  ({total}/{total})  Done.")

    df = pd.DataFrame(records)

    # ---- Strategy simulation -------------------------------------------------
    # Enter long if UP with prob > threshold, short if DOWN with prob > threshold
    # Otherwise stay in cash
    capital    = initial_capital
    equity     = [capital]
    equity_dates = [df["date"].iloc[0]]
    position_log = []

    for _, row in df.iterrows():
        prob   = row["combined_prob"]
        signal = row["pred_dir"]
        ret    = row["actual_ret"]

        if prob >= prob_threshold:
            if signal == "UP":
                trade_ret = ret
            else:
                trade_ret = -ret
        else:
            trade_ret = 0.0   # no trade, sit in cash

        capital *= (1 + trade_ret)
        equity.append(capital)
        equity_dates.append(row["date"])
        position_log.append({
            "date":      row["date"],
            "signal":    signal if prob >= prob_threshold else "CASH",
            "trade_ret": trade_ret,
            "capital":   capital,
        })

    equity     = np.array(equity)
    buy_hold   = initial_capital * (close_arr[warmup:] / close_arr[warmup])

    # ---- Metrics -------------------------------------------------------------
    total_trades    = int((df["combined_prob"] >= prob_threshold).sum())
    correct_trades  = int(df[df["combined_prob"] >= prob_threshold]["correct"].sum())
    accuracy        = correct_trades / max(1, total_trades)

    strategy_ret    = (equity[-1] - initial_capital) / initial_capital
    bh_ret          = (close_arr[-1] - close_arr[warmup]) / close_arr[warmup]

    # Max drawdown
    peak      = np.maximum.accumulate(equity)
    drawdown  = (equity - peak) / (peak + 1e-12)
    max_dd    = drawdown.min()

    # Sharpe (annualised, assume 252 periods/yr for daily, scale otherwise)
    eq_returns = np.diff(equity) / (equity[:-1] + 1e-12)
    sharpe     = (eq_returns.mean() / (eq_returns.std() + 1e-12)) * np.sqrt(252)

    # Win rate among entered trades
    entered = df[df["combined_prob"] >= prob_threshold]
    win_rate = (entered["actual_ret"].apply(
        lambda r: r if entered.loc[entered["actual_ret"] == r, "pred_dir"].values[0] == "UP"
        else -r) > 0).mean() if len(entered) > 0 else 0.0

    metrics = {
        "ticker":         ticker,
        "tf_key":         tf_key,
        "tf_name":        pred_cfg["name"],
        "total_bars":     n,
        "total_steps":    len(df),
        "total_trades":   total_trades,
        "correct_trades": correct_trades,
        "accuracy":       accuracy,
        "strategy_ret":   strategy_ret,
        "bh_ret":         bh_ret,
        "max_drawdown":   max_dd,
        "sharpe":         sharpe,
        "final_capital":  equity[-1],
        "initial_capital":initial_capital,
    }

    return df, equity, equity_dates, buy_hold, drawdown, metrics

#  PLOTTING

def style_ax(ax, title=""):
    ax.set_facecolor(MID)
    ax.tick_params(colors=DIM, labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor(GRID)
    if title:
        ax.set_title(title, color=TEXT, fontsize=9, fontweight="bold", pad=7)
    ax.xaxis.label.set_color(DIM)
    ax.yaxis.label.set_color(DIM)


def open_image(path):
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception:
        pass


def plot_backtest(df, equity, equity_dates, buy_hold, drawdown,
                  metrics, bt_cfg, ticker):

    fig = plt.figure(figsize=(20, 14), facecolor=DARK)
    fig.suptitle(
        f"{ticker.upper()}  |  Backtest Results  |  {metrics['tf_name']} Mode  |  "
        f"Walk-Forward {bt_cfg['bt_interval']} bars  ({bt_cfg['bt_period']})",
        fontsize=14, fontweight="bold", color=TEXT, y=0.98
    )

    gs = gridspec.GridSpec(3, 4, figure=fig,
                           hspace=0.55, wspace=0.40,
                           left=0.06, right=0.97,
                           top=0.93, bottom=0.05)

    dates   = pd.to_datetime(df["date"])
    eq_dates= pd.to_datetime(equity_dates)

    # ── Panel 1 (row 0, col 0-2): Equity curve + Buy & Hold ────────────
    ax_eq = fig.add_subplot(gs[0, :3])
    style_ax(ax_eq, "Equity Curve vs Buy & Hold")

    bh_scaled = metrics["initial_capital"] * (
        buy_hold / buy_hold[0] if len(buy_hold) > 0 else np.ones(len(equity)))

    ax_eq.plot(eq_dates, equity,
               color=GREEN, linewidth=1.8, label="Strategy", zorder=3)
    ax_eq.fill_between(eq_dates, equity, metrics["initial_capital"],
                       where=equity >= metrics["initial_capital"],
                       alpha=0.12, color=GREEN)
    ax_eq.fill_between(eq_dates, equity, metrics["initial_capital"],
                       where=equity < metrics["initial_capital"],
                       alpha=0.12, color=RED)

    bh_x = eq_dates[:len(bh_scaled)]
    ax_eq.plot(bh_x, bh_scaled[:len(eq_dates)],
               color=BLUE, linewidth=1.2, linestyle="--",
               label="Buy & Hold", alpha=0.8)
    ax_eq.axhline(metrics["initial_capital"], color=DIM, linewidth=0.8,
                  linestyle=":", alpha=0.6)
    ax_eq.set_ylabel("Portfolio Value ($)", fontsize=8)
    ax_eq.legend(fontsize=8, facecolor=GRID, edgecolor="none", labelcolor=TEXT)

    # Annotate final values
    ax_eq.text(0.99, 0.95,
               f"Strategy: ${metrics['final_capital']:,.0f}  "
               f"({metrics['strategy_ret']*100:+.1f}%)",
               transform=ax_eq.transAxes, ha="right", va="top",
               fontsize=8, color=GREEN,
               bbox=dict(boxstyle="round,pad=0.3", facecolor=GRID,
                         edgecolor=GREEN, lw=0.8))

    # ── Panel 2 (row 0, col 3): Metrics scorecard ──────────────────────
    ax_sc = fig.add_subplot(gs[0, 3])
    ax_sc.set_facecolor(MID)
    for sp in ax_sc.spines.values():
        sp.set_edgecolor(GRID)
    ax_sc.axis("off")
    ax_sc.set_title("Performance Metrics", color=TEXT,
                    fontsize=9, fontweight="bold", pad=7)
    ax_sc.set_xlim(0, 1)
    ax_sc.set_ylim(0, 1)

    scorecard = [
        ("Accuracy",        f"{metrics['accuracy']*100:.1f}%",
         GREEN if metrics['accuracy'] > 0.55 else RED),
        ("Total Trades",    f"{metrics['total_trades']}",             TEXT),
        ("Correct Trades",  f"{metrics['correct_trades']}",
         GREEN if metrics['correct_trades'] > metrics['total_trades']/2 else RED),
        ("Strategy Return", f"{metrics['strategy_ret']*100:+.1f}%",
         GREEN if metrics['strategy_ret'] > 0 else RED),
        ("Buy & Hold Ret.", f"{metrics['bh_ret']*100:+.1f}%",
         GREEN if metrics['bh_ret'] > 0 else RED),
        ("Max Drawdown",    f"{metrics['max_drawdown']*100:.1f}%",
         RED if metrics['max_drawdown'] < -0.15 else GOLD),
        ("Sharpe Ratio",    f"{metrics['sharpe']:.2f}",
         GREEN if metrics['sharpe'] > 1.0 else (GOLD if metrics['sharpe'] > 0 else RED)),
        ("Final Capital",   f"${metrics['final_capital']:,.0f}",
         GREEN if metrics['final_capital'] > metrics['initial_capital'] else RED),
    ]

    step = 0.90 / len(scorecard)
    for i, (label, val, col) in enumerate(scorecard):
        y = 0.93 - i * step
        ax_sc.text(0.05, y, label, va="center", fontsize=8, color=DIM)
        ax_sc.text(0.95, y, val,   va="center", ha="right",
                   fontsize=9, color=col, fontweight="bold")

    # ── Panel 3 (row 1, col 0-2): Drawdown ─────────────────────────────
    ax_dd = fig.add_subplot(gs[1, :3])
    style_ax(ax_dd, "Drawdown")
    ax_dd.fill_between(eq_dates, drawdown * 100, 0,
                       color=RED, alpha=0.6)
    ax_dd.plot(eq_dates, drawdown * 100, color=RED, linewidth=0.8)
    ax_dd.axhline(0, color=DIM, linewidth=0.7, linestyle="--")
    ax_dd.set_ylabel("Drawdown (%)", fontsize=8)
    ax_dd.text(0.99, 0.05,
               f"Max DD: {metrics['max_drawdown']*100:.1f}%",
               transform=ax_dd.transAxes, ha="right", va="bottom",
               fontsize=8, color=RED,
               bbox=dict(boxstyle="round,pad=0.3", facecolor=GRID,
                         edgecolor=RED, lw=0.8))

    # ── Panel 4 (row 1, col 3): Confusion matrix ────────────────────────
    ax_cm = fig.add_subplot(gs[1, 3])
    ax_cm.set_facecolor(MID)
    for sp in ax_cm.spines.values():
        sp.set_edgecolor(GRID)
    ax_cm.axis("off")
    ax_cm.set_title("Prediction Confusion Matrix", color=TEXT,
                    fontsize=9, fontweight="bold", pad=7)
    ax_cm.set_xlim(0, 1)
    ax_cm.set_ylim(0, 1)

    tp = int(((df["pred_dir"] == "UP")   & (df["actual_dir"] == "UP")).sum())
    fp = int(((df["pred_dir"] == "UP")   & (df["actual_dir"] == "DOWN")).sum())
    fn = int(((df["pred_dir"] == "DOWN") & (df["actual_dir"] == "UP")).sum())
    tn = int(((df["pred_dir"] == "DOWN") & (df["actual_dir"] == "DOWN")).sum())
    total_cm = tp + fp + fn + tn

    cells = [
        (0.12, 0.55, tp, "TP", GREEN),
        (0.55, 0.55, fp, "FP", RED),
        (0.12, 0.15, fn, "FN", RED),
        (0.55, 0.15, tn, "TN", GREEN),
    ]
    for cx, cy, val, lbl, col in cells:
        ax_cm.add_patch(FancyBboxPatch((cx, cy), 0.30, 0.30,
                                      boxstyle="round,pad=0.01",
                                      facecolor=col, alpha=0.20,
                                      edgecolor=col, lw=1.5))
        ax_cm.text(cx + 0.15, cy + 0.20, lbl,
                   ha="center", va="center", fontsize=9, color=DIM)
        ax_cm.text(cx + 0.15, cy + 0.10,
                   f"{val}  ({val/max(1,total_cm)*100:.0f}%)",
                   ha="center", va="center", fontsize=9,
                   color=col, fontweight="bold")

    ax_cm.text(0.12, 0.90, "Predicted UP",  fontsize=7, color=DIM, ha="center")
    ax_cm.text(0.55, 0.90, "Predicted DOWN",fontsize=7, color=DIM, ha="center")
    ax_cm.text(0.02, 0.70, "Actual\nUP",    fontsize=7, color=DIM, va="center")
    ax_cm.text(0.02, 0.30, "Actual\nDOWN",  fontsize=7, color=DIM, va="center")

    # ── Panel 5 (row 2, col 0-1): Rolling accuracy ──────────────────────
    ax_ra = fig.add_subplot(gs[2, :2])
    style_ax(ax_ra, "Rolling Accuracy (50-step window)")
    roll_acc = df["correct"].rolling(50, min_periods=10).mean() * 100
    ax_ra.plot(dates, roll_acc, color=PURP, linewidth=1.4, label="Rolling Acc.")
    ax_ra.axhline(50, color=DIM,  linewidth=0.8, linestyle="--", label="Random (50%)")
    ax_ra.axhline(metrics["accuracy"] * 100, color=GOLD, linewidth=0.8,
                  linestyle=":", label=f"Overall ({metrics['accuracy']*100:.1f}%)")
    ax_ra.fill_between(dates, roll_acc, 50,
                       where=roll_acc >= 50, alpha=0.12, color=GREEN)
    ax_ra.fill_between(dates, roll_acc, 50,
                       where=roll_acc < 50, alpha=0.12, color=RED)
    ax_ra.set_ylabel("Accuracy (%)", fontsize=8)
    ax_ra.set_ylim(0, 100)
    ax_ra.legend(fontsize=7, facecolor=GRID, edgecolor="none", labelcolor=TEXT)

    # ── Panel 6 (row 2, col 2): Probability distribution ────────────────
    ax_pd = fig.add_subplot(gs[2, 2])
    style_ax(ax_pd, "Signal Probability Distribution")
    correct_probs   = df[df["correct"]]["combined_prob"].values
    incorrect_probs = df[~df["correct"]]["combined_prob"].values
    ax_pd.hist(correct_probs,   bins=25, color=GREEN, alpha=0.7,
               label="Correct",   edgecolor="none")
    ax_pd.hist(incorrect_probs, bins=25, color=RED,   alpha=0.7,
               label="Incorrect", edgecolor="none")
    ax_pd.axvline(0.5, color=DIM,  linewidth=1.0, linestyle="--")
    ax_pd.axvline(0.55, color=GOLD, linewidth=0.8, linestyle=":",
                  label="Threshold")
    ax_pd.set_xlabel("Combined Probability", fontsize=8)
    ax_pd.set_ylabel("Count", fontsize=8)
    ax_pd.legend(fontsize=7, facecolor=GRID, edgecolor="none", labelcolor=TEXT)

    # ── Panel 7 (row 2, col 3): Per-trade returns scatter ───────────────
    ax_tr = fig.add_subplot(gs[2, 3])
    style_ax(ax_tr, "Trade Returns vs Signal Probability")
    entered = df[df["combined_prob"] >= 0.55]
    if len(entered) > 0:
        signed_ret = entered.apply(
            lambda r: r["actual_ret"] if r["pred_dir"] == "UP" else -r["actual_ret"],
            axis=1) * 100
        colors = [GREEN if r > 0 else RED for r in signed_ret]
        ax_tr.scatter(entered["combined_prob"], signed_ret,
                      c=colors, alpha=0.5, s=12, edgecolors="none")
        ax_tr.axhline(0, color=DIM, linewidth=0.8, linestyle="--")
        ax_tr.axvline(0.55, color=GOLD, linewidth=0.7, linestyle=":")
        ax_tr.set_xlabel("Signal Probability", fontsize=8)
        ax_tr.set_ylabel("Trade Return (%)", fontsize=8)
    else:
        ax_tr.text(0.5, 0.5, "No trades above threshold",
                   ha="center", va="center", color=DIM, fontsize=9)

    # ── Save ────────────────────────────────────────────────────────────
    filename = f"{ticker.upper()}_{metrics['tf_name'].replace(' ','_')}_backtest.png"
    plt.savefig(filename, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close(fig)
    print(f"\n  Chart saved as: {os.path.abspath(filename)}")
    open_image(os.path.abspath(filename))

#  ENTRY POINT

if __name__ == "__main__":
    print("\n" + "=" * 62)
    print("  BACKTESTER  -  Stock Direction Predictor")
    print("  Walk-Forward | Shannon Entropy | Monte Carlo | Technicals")
    print("=" * 62)

    print("""
  Choose the timeframe to backtest:

    1  Scalping       ->  daily bars proxy  |  2-year history
    2  Day Trading    ->  1-hr  bars        |  6-month history
    3  Swing Trading  ->  daily bars        |  3-year history
    4  Long-Term      ->  daily bars        |  5-year history
    """)

    tf_key = input("  Enter timeframe [1/2/3/4]: ").strip()
    if tf_key not in BT_CONFIG:
        print("  Invalid - defaulting to Long-Term (4).")
        tf_key = "4"

    raw     = input("\n  Enter ticker(s) (comma-separated): ").strip()
    tickers = [t.strip().upper() for t in raw.split(",") if t.strip()]

    cap_str = input("\n  Starting capital (default 10000): ").strip()
    capital = float(cap_str) if cap_str.replace(".", "").isdigit() else 10000.0

    thr_str = input("  Min probability threshold to trade (default 0.55): ").strip()
    threshold = float(thr_str) if thr_str.replace(".", "").isdigit() else 0.55
    threshold = max(0.50, min(0.95, threshold))

    mc_str  = input("  MC simulations per step (default 200, max 500): ").strip()
    n_mc    = int(mc_str) if mc_str.isdigit() else 200
    n_mc    = max(50, min(500, n_mc))

    if not tickers:
        print("  No tickers entered. Exiting.")
        sys.exit(0)

    bt_cfg = BT_CONFIG[tf_key]

    for ticker in tickers:
        print(f"\n{'='*62}")
        print(f"  Backtesting: {ticker}  [{TIMEFRAMES[bt_cfg['pred_cfg_key']]['name']} mode]")
        print(f"{'='*62}")
        try:
            df, equity, equity_dates, buy_hold, drawdown, metrics = run_backtest(
                ticker, tf_key,
                initial_capital=capital,
                n_mc=n_mc,
                prob_threshold=threshold,
            )

            print(f"\n  --- Results for {ticker} ---")
            print(f"  Accuracy        : {metrics['accuracy']*100:.1f}%")
            print(f"  Total Trades    : {metrics['total_trades']}")
            print(f"  Strategy Return : {metrics['strategy_ret']*100:+.1f}%")
            print(f"  Buy & Hold Ret  : {metrics['bh_ret']*100:+.1f}%")
            print(f"  Max Drawdown    : {metrics['max_drawdown']*100:.1f}%")
            print(f"  Sharpe Ratio    : {metrics['sharpe']:.2f}")
            print(f"  Final Capital   : ${metrics['final_capital']:,.2f}")

            plot_backtest(df, equity, equity_dates, buy_hold, drawdown,
                          metrics, bt_cfg, ticker)

        except Exception as e:
            print(f"\n  ERROR  {ticker}: {e}")
            import traceback; traceback.print_exc()

    print("\n  Backtest complete.\n")