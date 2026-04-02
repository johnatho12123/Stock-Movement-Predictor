"""
Stock Direction Predictor - Multi-Timeframe
============================================
Combines:
  - Shannon Entropy
  - Monte Carlo Simulation (Geometric Brownian Motion)
  - Technical Analysis (RSI, EMA, MACD, Bollinger, VWAP)
  - Fundamental Analysis (P/E, EPS, Margins, Revenue)

Timeframe Modes:
  1  Scalping      (1-min bars, 1-day lookback,   30-min forecast)
  2  Day Trading   (5-min bars, 5-day lookback,   1-day forecast)
  3  Swing Trading (1-hr  bars, 60-day lookback,  2-week forecast)
  4  Long-Term     (1-day bars, 2-yr  lookback,   6-month forecast)
"""

import os
import sys
import subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")   # always write to file; avoids display issues
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import yfinance as yf
from scipy.stats import norm
import warnings
warnings.filterwarnings("ignore")

#  TIMEFRAME CONFIGURATIONS

TIMEFRAMES = {
    "1": {
        "name":          "Scalping",
        "interval":      "1m",
        "period":        "1d",
        "forecast_bars": 30,
        "dt_fraction":   1 / (252 * 390),
        "annualise":     252 * 390,
        "bar_label":     "Minutes",
        "horizon_label": "30-Min Forecast",
        "w_technical":   0.60,
        "w_mc":          0.35,
        "w_fund":        0.05,
        "indicators":    ["rsi", "vwap", "ema9", "ema21"],
        "rsi_period":    9,
        "description":   "Ultra-short | 1-min bars | 30-min horizon",
    },
    "2": {
        "name":          "Day Trading",
        "interval":      "5m",
        "period":        "5d",
        "forecast_bars": 78,
        "dt_fraction":   5 / (252 * 390),
        "annualise":     252 * 78,
        "bar_label":     "5-Min Bars",
        "horizon_label": "1-Day Forecast",
        "w_technical":   0.50,
        "w_mc":          0.40,
        "w_fund":        0.10,
        "indicators":    ["rsi", "vwap", "ema9", "ema21", "macd"],
        "rsi_period":    14,
        "description":   "Intraday | 5-min bars | 1-day horizon",
    },
    "3": {
        "name":          "Swing Trading",
        "interval":      "1h",
        "period":        "60d",
        "forecast_bars": 98,
        "dt_fraction":   1 / (252 * 6.5),
        "annualise":     252 * 6.5,
        "bar_label":     "Hours",
        "horizon_label": "2-Week Forecast",
        "w_technical":   0.35,
        "w_mc":          0.45,
        "w_fund":        0.20,
        "indicators":    ["rsi", "ema20", "ema50", "macd", "bollinger"],
        "rsi_period":    14,
        "description":   "Multi-day | 1-hr bars | 2-week horizon",
    },
    "4": {
        "name":          "Long-Term",
        "interval":      "1d",
        "period":        "2y",
        "forecast_bars": 126,
        "dt_fraction":   1 / 252,
        "annualise":     252,
        "bar_label":     "Days",
        "horizon_label": "6-Month Forecast",
        "w_technical":   0.15,
        "w_mc":          0.40,
        "w_fund":        0.45,
        "indicators":    ["rsi", "ema50", "ema200", "bollinger"],
        "rsi_period":    14,
        "description":   "Position | Daily bars | 6-month horizon",
    },
}

# Colour palette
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

#  DATA FETCH


def fetch_data(ticker, interval, period):
    stock = yf.Ticker(ticker)
    hist  = stock.history(period=period, interval=interval)
    if hist.empty:
        raise ValueError(f"No data for '{ticker}'. Check the symbol / market hours.")
    return stock, hist


#  TECHNICAL INDICATORS

def compute_rsi(close, period=14):
    delta = np.diff(close)
    gain  = np.where(delta > 0, delta, 0.0)
    loss  = np.where(delta < 0, -delta, 0.0)
    avg_g = np.convolve(gain, np.ones(period) / period, mode="valid")
    avg_l = np.convolve(loss, np.ones(period) / period, mode="valid")
    rs    = np.where(avg_l == 0, 100.0, avg_g / (avg_l + 1e-12))
    rsi   = 100 - 100 / (1 + rs)
    pad   = np.full(len(close) - len(rsi), np.nan)
    return np.concatenate([pad, rsi])


def compute_ema(close, span):
    alpha  = 2 / (span + 1)
    ema    = np.zeros_like(close, dtype=float)
    ema[0] = close[0]
    for i in range(1, len(close)):
        ema[i] = alpha * close[i] + (1 - alpha) * ema[i - 1]
    return ema


def compute_macd(close):
    ema12  = compute_ema(close, 12)
    ema26  = compute_ema(close, 26)
    macd   = ema12 - ema26
    signal = compute_ema(macd, 9)
    return macd, signal


def compute_bollinger(close, window=20):
    mid = np.array([np.mean(close[max(0, i - window): i + 1]) for i in range(len(close))])
    std = np.array([np.std(close[max(0, i - window): i + 1])  for i in range(len(close))])
    return mid + 2 * std, mid, mid - 2 * std


def compute_vwap(hist):
    typ = (hist["High"].values + hist["Low"].values + hist["Close"].values) / 3
    vol = hist["Volume"].values.astype(float)
    vol = np.where(vol == 0, 1e-9, vol)
    return np.cumsum(typ * vol) / np.cumsum(vol)


def technical_score(hist, cfg):
    close      = hist["Close"].values
    score      = 0.0
    details    = {}
    indicators = cfg["indicators"]
    ema_values = {}

    if "rsi" in indicators:
        rsi      = compute_rsi(close, cfg["rsi_period"])
        last_rsi = rsi[~np.isnan(rsi)][-1]
        details["RSI"] = f"{last_rsi:.1f}"
        if last_rsi < 30:
            score += 1.0
        elif last_rsi > 70:
            score -= 1.0
        else:
            score += (50 - last_rsi) / 50 * 0.5

    if "vwap" in indicators:
        vwap = compute_vwap(hist)
        details["VWAP"] = f"${vwap[-1]:.2f}"
        score += 0.5 if close[-1] > vwap[-1] else -0.5

    ema_keys = [k for k in indicators if k.startswith("ema")]
    for k in ema_keys:
        span = int(k.replace("ema", ""))
        ema_values[span] = compute_ema(close, span)
        details[f"EMA{span}"] = f"${ema_values[span][-1]:.2f}"
    spans = sorted(ema_values.keys())
    if len(spans) >= 2:
        score += 0.5 if ema_values[spans[0]][-1] > ema_values[spans[-1]][-1] else -0.5

    if "macd" in indicators:
        macd_line, signal_line = compute_macd(close)
        details["MACD"] = f"{macd_line[-1]:.4f}"
        score += 0.5 if macd_line[-1] > signal_line[-1] else -0.5

    if "bollinger" in indicators:
        upper, _, lower = compute_bollinger(close)
        pct_b = (close[-1] - lower[-1]) / (upper[-1] - lower[-1] + 1e-9)
        details["Bollinger %B"] = f"{pct_b:.2f}"
        if pct_b < 0.2:
            score += 0.5
        elif pct_b > 0.8:
            score -= 0.5

    return score, details, ema_values


def technical_probability(score, max_score=3.5):
    clamped = max(-max_score, min(max_score, score))
    return 0.25 + 0.50 * ((clamped + max_score) / (2 * max_score))

#  SHANNON ENTROPY

def compute_shannon_entropy(returns, bins=20):
    counts, _ = np.histogram(returns, bins=bins, density=False)
    counts    = counts[counts > 0]
    probs     = counts / counts.sum()
    return -np.sum(probs * np.log2(probs))


def entropy_confidence(entropy, max_entropy):
    return 1.0 - (entropy / max_entropy)

#  MONTE CARLO

def monte_carlo(last_price, mu_annual, sigma_annual, n_bars, dt, n_sims=1000):
    paths       = np.zeros((n_sims, n_bars))
    paths[:, 0] = last_price
    for t in range(1, n_bars):
        z           = np.random.standard_normal(n_sims)
        paths[:, t] = paths[:, t - 1] * np.exp(
            (mu_annual - 0.5 * sigma_annual ** 2) * dt
            + sigma_annual * np.sqrt(dt) * z
        )
    return paths


def mc_probability(paths, last_price):
    final = paths[:, -1]
    return np.mean(final > last_price), final


#  FUNDAMENTAL ANALYSIS

def fundamental_score(stock):
    info    = stock.info
    score   = 0
    details = {}

    pe = info.get("forwardPE") or info.get("trailingPE")
    details["P/E Ratio"]     = f"{pe:.2f}"        if pe     is not None else "N/A"
    if pe     is not None: score += 1 if pe < 25        else -1

    eps = info.get("earningsGrowth")
    details["EPS Growth"]    = f"{eps*100:.1f}%"   if eps    is not None else "N/A"
    if eps    is not None: score += 1 if eps > 0        else -1

    margin = info.get("profitMargins")
    details["Profit Margin"] = f"{margin*100:.1f}%" if margin is not None else "N/A"
    if margin is not None: score += 1 if margin > 0.10  else -1

    rev = info.get("revenueGrowth")
    details["Revenue Growth"]= f"{rev*100:.1f}%"   if rev    is not None else "N/A"
    if rev    is not None: score += 1 if rev > 0        else -1

    details["Sector"]     = info.get("sector", "N/A")
    mc_val = info.get("marketCap")
    details["Market Cap"] = f"${mc_val/1e9:.2f}B" if mc_val else "N/A"

    return score, details


def fundamental_probability(score, max_score=4):
    return 0.30 + 0.40 * ((score + max_score) / (2 * max_score))


#  COMBINED PREDICTION

def combined_prediction(mc_prob, entropy_conf, tech_prob, fund_prob, cfg):
    mc_adj    = 0.5 + (mc_prob - 0.5) * (0.5 + 0.5 * entropy_conf)
    raw       = (cfg["w_technical"] * tech_prob
                 + cfg["w_mc"]      * mc_adj
                 + cfg["w_fund"]    * fund_prob)
    direction = "UP" if raw > 0.5 else "DOWN"
    return raw, direction

#  PLOTTING  (saves PNG, then opens it with the OS viewer)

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
    """Open the saved PNG with the OS default viewer."""
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception:
        pass   # silently skip if no viewer available


def plot_dashboard(ticker, hist, paths, final_prices, last_price,
                   mc_prob_up, combined_prob, direction,
                   entropy, entropy_conf,
                   tech_score_val, tech_details, ema_values,
                   fund_score, fund_details, cfg):

    accent = GREEN if direction == "UP" else RED
    close  = hist["Close"].values
    index  = hist.index

    fig = plt.figure(figsize=(20, 13), facecolor=DARK)
    fig.suptitle(
        f"{ticker.upper()}  |  {cfg['name']} Analysis  |  {cfg['description']}",
        fontsize=15, fontweight="bold", color=TEXT, y=0.98
    )

    gs = gridspec.GridSpec(3, 4, figure=fig,
                           hspace=0.55, wspace=0.38,
                           left=0.06, right=0.97,
                           top=0.93, bottom=0.05)

    # ── Row 0, col 0-1: Price + overlays ──────────────────────────────
    ax_price = fig.add_subplot(gs[0, :2])
    style_ax(ax_price,
             f"{ticker.upper()} Price  [{cfg['interval']} bars | {cfg['period']} lookback]")
    ax_price.plot(index, close, color=BLUE, linewidth=1.2, label="Price", zorder=3)
    ax_price.fill_between(index, close, close.min(), alpha=0.10, color=BLUE)

    ema_colors = [GOLD, GREEN, PURP, RED]
    for i, (span, arr) in enumerate(sorted(ema_values.items())):
        ax_price.plot(index, arr, linewidth=0.9,
                      color=ema_colors[i % len(ema_colors)],
                      linestyle="--", alpha=0.85, label=f"EMA{span}")

    if "vwap" in cfg["indicators"]:
        vwap_arr = compute_vwap(hist)
        ax_price.plot(index, vwap_arr, color="#ff7b72", linewidth=1.0,
                      linestyle=":", label="VWAP")

    if "bollinger" in cfg["indicators"]:
        upper_bb, _, lower_bb = compute_bollinger(close)
        ax_price.fill_between(index, upper_bb, lower_bb, alpha=0.06, color=PURP)
        ax_price.plot(index, upper_bb, color=PURP, linewidth=0.6, alpha=0.45, label="BB")
        ax_price.plot(index, lower_bb, color=PURP, linewidth=0.6, alpha=0.45)

    ax_price.set_ylabel("Price ($)", fontsize=8)
    ax_price.legend(fontsize=6.5, facecolor=GRID, edgecolor="none",
                    labelcolor=TEXT, ncol=5, loc="upper left")

    # ── Row 0, col 2: RSI ─────────────────────────────────────────────
    ax_rsi = fig.add_subplot(gs[0, 2])
    style_ax(ax_rsi, f"RSI ({cfg['rsi_period']})")
    rsi_arr = compute_rsi(close, cfg["rsi_period"])
    valid   = ~np.isnan(rsi_arr)
    ax_rsi.plot(index[valid], rsi_arr[valid], color=PURP, linewidth=1.2)
    ax_rsi.axhline(70, color=RED,   linewidth=0.8, linestyle="--", alpha=0.7, label="OB 70")
    ax_rsi.axhline(30, color=GREEN, linewidth=0.8, linestyle="--", alpha=0.7, label="OS 30")
    ax_rsi.axhline(50, color=DIM,   linewidth=0.6, linestyle=":",  alpha=0.5)
    ax_rsi.fill_between(index[valid], rsi_arr[valid], 50,
                        where=rsi_arr[valid] > 50, alpha=0.13, color=GREEN)
    ax_rsi.fill_between(index[valid], rsi_arr[valid], 50,
                        where=rsi_arr[valid] < 50, alpha=0.13, color=RED)
    ax_rsi.set_ylim(0, 100)
    ax_rsi.set_ylabel("RSI", fontsize=8)
    ax_rsi.legend(fontsize=6.5, facecolor=GRID, edgecolor="none", labelcolor=TEXT)

    # ── Row 0, col 3: MACD or Volume ──────────────────────────────────
    ax_macd = fig.add_subplot(gs[0, 3])
    if "macd" in cfg["indicators"]:
        style_ax(ax_macd, "MACD (12, 26, 9)")
        ml, sl = compute_macd(close)
        hh     = ml - sl
        ax_macd.plot(index, ml, color=BLUE, linewidth=1.1, label="MACD")
        ax_macd.plot(index, sl, color=GOLD, linewidth=1.1, label="Signal")
        bar_c = [GREEN if v >= 0 else RED for v in hh]
        ax_macd.bar(index, hh, color=bar_c, alpha=0.45, width=0.5)
        ax_macd.axhline(0, color=DIM, linewidth=0.7, linestyle="--")
        ax_macd.legend(fontsize=6.5, facecolor=GRID, edgecolor="none", labelcolor=TEXT)
    else:
        style_ax(ax_macd, "Volume")
        vol_c = [GREEN if c >= o else RED
                 for c, o in zip(hist["Close"].values, hist["Open"].values)]
        ax_macd.bar(index, hist["Volume"].values, color=vol_c, alpha=0.7)
        ax_macd.set_ylabel("Volume", fontsize=8)

    # ── Row 1, col 0-1: Monte Carlo paths ─────────────────────────────
    ax_mc = fig.add_subplot(gs[1, :2])
    style_ax(ax_mc,
             f"Monte Carlo Simulation  (n=1000 | {cfg['forecast_bars']} "
             f"{cfg['bar_label']} | {cfg['horizon_label']})")
    bars_arr = np.arange(paths.shape[1])
    for i in range(0, min(300, paths.shape[0]), 6):
        clr = GREEN if paths[i, -1] > last_price else RED
        ax_mc.plot(bars_arr, paths[i], color=clr, alpha=0.04, linewidth=0.5)
    p10    = np.percentile(paths, 10, axis=0)
    p25    = np.percentile(paths, 25, axis=0)
    p75    = np.percentile(paths, 75, axis=0)
    p90    = np.percentile(paths, 90, axis=0)
    median = np.percentile(paths, 50, axis=0)
    ax_mc.fill_between(bars_arr, p10, p90, color=BLUE, alpha=0.10, label="10-90th pct")
    ax_mc.fill_between(bars_arr, p25, p75, color=BLUE, alpha=0.20, label="25-75th pct")
    ax_mc.plot(bars_arr, median, color=BLUE, linewidth=2.0, label="Median")
    ax_mc.axhline(last_price, color=GOLD, linewidth=1.2, linestyle="--",
                  label=f"Current ${last_price:.2f}")
    ax_mc.set_xlabel(cfg["bar_label"], fontsize=8)
    ax_mc.set_ylabel("Price ($)", fontsize=8)
    ax_mc.legend(fontsize=7, facecolor=GRID, edgecolor="none",
                 labelcolor=TEXT, ncol=2)

    # ── Row 1, col 2: Final price distribution ────────────────────────
    ax_dist = fig.add_subplot(gs[1, 2])
    style_ax(ax_dist, f"Final Price Distribution ({cfg['horizon_label']})")
    _, bins_h, patches_h = ax_dist.hist(
        final_prices, bins=50, density=True, edgecolor="none", alpha=0.88)
    for patch, left in zip(patches_h, bins_h[:-1]):
        patch.set_facecolor(GREEN if left > last_price else RED)
    mu_f, std_f = norm.fit(final_prices)
    x_fit = np.linspace(final_prices.min(), final_prices.max(), 300)
    ax_dist.plot(x_fit, norm.pdf(x_fit, mu_f, std_f),
                 color=BLUE, linewidth=1.8, label="Normal fit")
    ax_dist.axvline(last_price, color=GOLD, linewidth=1.5, linestyle="--",
                    label=f"Now ${last_price:.2f}")
    ax_dist.set_xlabel("Price ($)", fontsize=8)
    ax_dist.set_ylabel("Density", fontsize=8)
    ax_dist.legend(fontsize=7, facecolor=GRID, edgecolor="none", labelcolor=TEXT)

    # ── Row 1, col 3: Returns + Shannon Entropy ───────────────────────
    ax_ret = fig.add_subplot(gs[1, 3])
    style_ax(ax_ret, "Returns + Shannon Entropy")
    pct_ret = (close[1:] / close[:-1] - 1) * 100
    ax_ret.hist(pct_ret, bins=35, color=BLUE, alpha=0.82, edgecolor="none")
    ax_ret.axvline(0, color=GOLD, linewidth=1.2, linestyle="--")
    ax_ret.set_xlabel("Return (%)", fontsize=8)
    ax_ret.set_ylabel("Count", fontsize=8)
    ax_ret.text(0.97, 0.93, f"H = {entropy:.3f} bits",
                transform=ax_ret.transAxes, ha="right", va="top", fontsize=8, color=GOLD,
                bbox=dict(boxstyle="round,pad=0.3", facecolor=GRID, edgecolor=GOLD, lw=0.8))
    ax_ret.text(0.97, 0.76, f"Confidence = {entropy_conf*100:.1f}%",
                transform=ax_ret.transAxes, ha="right", va="top", fontsize=8, color=PURP,
                bbox=dict(boxstyle="round,pad=0.3", facecolor=GRID, edgecolor=PURP, lw=0.8))

    # ── Row 2, col 0-1: Prediction gauge ──────────────────────────────
    ax_g = fig.add_subplot(gs[2, :2])
    ax_g.set_facecolor(MID)
    for sp in ax_g.spines.values():
        sp.set_edgecolor(GRID)
    ax_g.axis("off")
    ax_g.set_title("Prediction Summary", color=TEXT,
                   fontsize=10, fontweight="bold", pad=8)
    ax_g.set_xlim(0, 1)
    ax_g.set_ylim(0, 1)

    cx, cy, cr = 0.18, 0.52, 0.28
    th_full = np.linspace(0, 2 * np.pi, 400)
    ax_g.plot(cx + cr * np.cos(th_full), cy + cr * np.sin(th_full),
              color=GRID, linewidth=10)
    arc_end = 2 * np.pi * combined_prob
    th_arc  = np.linspace(np.pi / 2, np.pi / 2 - arc_end, 400)
    ax_g.plot(cx + cr * np.cos(th_arc), cy + cr * np.sin(th_arc),
              color=accent, linewidth=10)
    ax_g.text(cx, cy + 0.04, f"{combined_prob*100:.1f}%",
              ha="center", va="center", fontsize=26, fontweight="bold", color=accent)
    dir_symbol = "UP  ^" if direction == "UP" else "DOWN  v"
    ax_g.text(cx, cy - 0.13, dir_symbol,
              ha="center", va="center", fontsize=13, fontweight="bold", color=accent)
    ax_g.text(cx, 0.06, cfg["name"],
              ha="center", va="center", fontsize=9, color=DIM)

    conf_label = ("Low Confidence"    if abs(combined_prob - 0.5) < 0.08 else
                  "Medium Confidence" if abs(combined_prob - 0.5) < 0.15 else
                  "High Confidence")
    conf_color = RED if "Low" in conf_label else (GOLD if "Medium" in conf_label else GREEN)
    ax_g.text(cx, 0.93, conf_label,
              ha="center", va="center", fontsize=9, fontweight="bold", color=conf_color)

    wt_labels  = ["Technical", "Monte Carlo", "Fundamentals", "Entropy Adj."]
    wt_vals    = [
        technical_probability(tech_score_val),
        mc_prob_up,
        fundamental_probability(fund_score),
        0.5 + (mc_prob_up - 0.5) * entropy_conf,
    ]
    wt_weights = [cfg["w_technical"], cfg["w_mc"], cfg["w_fund"], 0.0]
    for j, (lbl, val, ww) in enumerate(zip(wt_labels, wt_vals, wt_weights)):
        by     = 0.78 - j * 0.18
        ww_str = f"  wt={ww*100:.0f}%" if ww > 0 else "  (signal)"
        ax_g.text(0.42, by + 0.06, lbl + ww_str, va="center", fontsize=8, color=DIM)
        bw   = max(0.01, min(0.52, val * 0.52))
        bc   = GREEN if val >= 0.5 else RED
        ax_g.add_patch(FancyBboxPatch((0.42, by), bw, 0.08,
                                     boxstyle="round,pad=0.004",
                                     facecolor=bc, alpha=0.75, edgecolor="none"))
        ax_g.text(0.42 + bw + 0.02, by + 0.04,
                  f"{val*100:.0f}%", va="center", fontsize=8, color=TEXT)

    # ── Row 2, col 2: Technical indicators table ──────────────────────
    ax_tech = fig.add_subplot(gs[2, 2])
    ax_tech.set_facecolor(MID)
    for sp in ax_tech.spines.values():
        sp.set_edgecolor(GRID)
    ax_tech.axis("off")
    ax_tech.set_title("Technical Indicators", color=TEXT,
                      fontsize=9, fontweight="bold", pad=7)
    ax_tech.set_xlim(0, 1)
    ax_tech.set_ylim(-0.1, 1.0)

    rows_t = list(tech_details.items())
    step_t = 0.85 / max(len(rows_t) + 1, 1)
    for i, (k, v) in enumerate(rows_t):
        y = 0.88 - i * step_t
        ax_tech.text(0.05, y, k,      va="center", fontsize=8, color=DIM)
        ax_tech.text(0.95, y, str(v), va="center", ha="right", fontsize=8, color=TEXT)

    ts_norm = (tech_score_val + 3.5) / 7.0
    ts_clr  = GREEN if tech_score_val >= 0 else RED
    ax_tech.text(0.05, 0.04, f"Tech Score: {tech_score_val:+.1f}",
                 fontsize=8, color=ts_clr, fontweight="bold")
    ax_tech.add_patch(FancyBboxPatch((0.05, -0.04), 0.90 * ts_norm, 0.045,
                                    boxstyle="round,pad=0.004",
                                    facecolor=ts_clr, alpha=0.7, edgecolor="none"))

    # ── Row 2, col 3: Fundamental table ───────────────────────────────
    ax_fund = fig.add_subplot(gs[2, 3])
    ax_fund.set_facecolor(MID)
    for sp in ax_fund.spines.values():
        sp.set_edgecolor(GRID)
    ax_fund.axis("off")
    ax_fund.set_title(
        f"Fundamental Analysis  (wt={cfg['w_fund']*100:.0f}%)",
        color=TEXT, fontsize=9, fontweight="bold", pad=7)
    ax_fund.set_xlim(0, 1)
    ax_fund.set_ylim(-0.1, 1.0)

    rows_f = list(fund_details.items())
    step_f = 0.85 / max(len(rows_f) + 1, 1)
    for i, (k, v) in enumerate(rows_f):
        y = 0.88 - i * step_f
        ax_fund.text(0.05, y, k,      va="center", fontsize=8, color=DIM)
        ax_fund.text(0.95, y, str(v), va="center", ha="right", fontsize=8, color=TEXT)

    fs_norm = (fund_score + 4) / 8.0
    fs_clr  = GREEN if fund_score >= 0 else RED
    ax_fund.text(0.05, 0.04, f"Fund Score: {fund_score:+d}",
                 fontsize=8, color=fs_clr, fontweight="bold")
    ax_fund.add_patch(FancyBboxPatch((0.05, -0.04), 0.90 * fs_norm, 0.045,
                                    boxstyle="round,pad=0.004",
                                    facecolor=fs_clr, alpha=0.7, edgecolor="none"))

    # Save and open
    filename = f"{ticker.upper()}_{cfg['name'].replace(' ', '_')}_analysis.png"
    plt.savefig(filename, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close(fig)
    print(f"\n  Chart saved as: {os.path.abspath(filename)}")
    print("  Opening chart...")
    open_image(os.path.abspath(filename))


#  MAIN PIPELINE


def analyze_stock(ticker, cfg, n_sims=1000):
    sep = "=" * 62
    print(f"\n{sep}")
    print(f"  {ticker.upper()}  |  {cfg['name'].upper()} MODE")
    print(f"  {cfg['description']}")
    print(sep)

    stock, hist = fetch_data(ticker, cfg["interval"], cfg["period"])
    close       = hist["Close"].values
    last_price  = close[-1]

    log_ret = np.diff(np.log(close))
    mu_ann  = log_ret.mean() * cfg["annualise"]
    sig_ann = log_ret.std()  * np.sqrt(cfg["annualise"])

    print(f"  Last price   : ${last_price:.4f}")
    print(f"  Ann. drift u : {mu_ann*100:.2f}%")
    print(f"  Ann. vol   s : {sig_ann*100:.2f}%")

    entropy  = compute_shannon_entropy(log_ret)
    max_ent  = np.log2(20)
    ent_conf = entropy_confidence(entropy, max_ent)
    print(f"\n  Shannon H    : {entropy:.4f} bits")
    print(f"  Entropy Conf : {ent_conf*100:.1f}%")

    tech_s, tech_details, ema_values = technical_score(hist, cfg)
    tech_prob = technical_probability(tech_s)
    print(f"\n  Tech Score   : {tech_s:+.2f}")
    for k, v in tech_details.items():
        print(f"    {k:<22}: {v}")

    paths = monte_carlo(last_price, mu_ann, sig_ann,
                        cfg["forecast_bars"], cfg["dt_fraction"], n_sims)
    mc_prob_up, final_prices = mc_probability(paths, last_price)
    print(f"\n  MC Prob UP   : {mc_prob_up*100:.1f}%")
    print(f"  MC Prob DOWN : {(1 - mc_prob_up)*100:.1f}%")

    fund_s, fund_details = fundamental_score(stock)
    fund_prob = fundamental_probability(fund_s)
    print(f"\n  Fund Score   : {fund_s:+d}")
    for k, v in fund_details.items():
        print(f"    {k:<22}: {v}")

    combined_prob, direction = combined_prediction(
        mc_prob_up, ent_conf, tech_prob, fund_prob, cfg)

    conf_lbl = ("Low Confidence"    if abs(combined_prob - 0.5) < 0.08 else
                "Medium Confidence" if abs(combined_prob - 0.5) < 0.15 else
                "High Confidence")

    print(f"\n{'-'*62}")
    print(f"  DIRECTION    : {direction}")
    print(f"  PROBABILITY  : {combined_prob*100:.1f}%")
    print(f"  CONFIDENCE   : {conf_lbl}")
    print(f"{'-'*62}")

    plot_dashboard(
        ticker, hist, paths, final_prices, last_price,
        mc_prob_up, combined_prob, direction,
        entropy, ent_conf,
        tech_s, tech_details, ema_values,
        fund_s, fund_details, cfg
    )


#  ENTRY POINT

if __name__ == "__main__":
    print("\n" + "=" * 62)
    print("  STOCK DIRECTION PREDICTOR  -  Multi-Timeframe Edition")
    print("  Shannon Entropy | Monte Carlo | Technicals | Fundamentals")
    print("=" * 62)

    print("""
  Choose your trading style:

    1  Scalping      -  1-min bars  |  30-min forecast
                        Indicators: RSI(9), VWAP, EMA9/21
                        Weights: Technical 60% | MC 35% | Fundamentals 5%

    2  Day Trading   -  5-min bars  |  1-day  forecast
                        Indicators: RSI(14), VWAP, EMA9/21, MACD
                        Weights: Technical 50% | MC 40% | Fundamentals 10%

    3  Swing Trading -  1-hr  bars  |  2-week forecast
                        Indicators: RSI(14), EMA20/50, MACD, Bollinger
                        Weights: Technical 35% | MC 45% | Fundamentals 20%

    4  Long-Term     -  Daily bars  |  6-month forecast
                        Indicators: RSI(14), EMA50/200, Bollinger
                        Weights: Technical 15% | MC 40% | Fundamentals 45%
    """)

    tf_choice = input("  Enter timeframe [1/2/3/4]: ").strip()
    if tf_choice not in TIMEFRAMES:
        print("  Invalid choice - defaulting to Day Trading (2).")
        tf_choice = "2"

    cfg = TIMEFRAMES[tf_choice]

    raw     = input(f"\n  Enter ticker(s) for {cfg['name']}"
                    f" (comma-separated): ").strip()
    tickers = [t.strip().upper() for t in raw.split(",") if t.strip()]

    if not tickers:
        print("  No tickers entered. Exiting.")
    else:
        for ticker in tickers:
            try:
                analyze_stock(ticker, cfg)
            except Exception as e:
                print(f"\n  ERROR  {ticker}: {e}")

    print("\n  Done.\n")