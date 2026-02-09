"""
Gold Trading Strategy: Dynamic Blend of Momentum and Term Structure

The idea is simple:
- Term structure (futures slope) works well most of the time when gold is range-bound
- Momentum works well during strong trends but fails in choppy markets
- We want to use term structure as the base, and only add momentum when there's
  clear evidence of a trend starting

Instead of trying to predict which regime we're in (which is hard and laggy),
we look for "trigger signals" that suggest a trend might be happening:
1. Volatility spiking (something is happening)
2. Price breaking out of recent range (trend has started)
3. Momentum signal itself is strong (if momentum says there's a trend, maybe there is)
4. Price moving efficiently in one direction (real trend vs noise)

When multiple triggers agree, we increase the momentum weight.
When triggers are quiet, we stick with term structure.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# =============================================================================
# Load and prepare data
# =============================================================================

gold_etf = pd.read_excel(Path("data") / "Gold ETF.xlsx", index_col=0, parse_dates=True)
gold_futures = pd.read_excel(Path("data") / "Gold Futures.xlsx", index_col=0, parse_dates=True)

df = gold_etf.join(gold_futures, how="inner")
df["returns"] = df["IAU US Equity"].pct_change()
price = df["IAU US Equity"]


# =============================================================================
# Strategy 1: Momentum
# 
# Look at 20-day price change, normalize by recent volatility, squash with tanh
# Positive = price has been going up = go long
# Negative = price has been going down = go short
# =============================================================================

momentum_raw = price.pct_change(20)
momentum_vol = momentum_raw.rolling(60).std()
signal_momentum = np.tanh(momentum_raw / momentum_vol)


# =============================================================================
# Strategy 2: Term Structure Slope
#
# Compare near-term futures (GC1) to far-term futures (GC4)
# Backwardation (GC1 > GC4) is usually bullish for spot gold
# Contango (GC1 < GC4) is usually bearish
#
# We normalize this as a z-score over the past year and use tanh to bound it
# =============================================================================

# slope > 0 means backwardation (bullish), slope < 0 means contango (bearish)
slope = (df["GC1 Comdty"] - df["GC4 Comdty"]) / df["GC1 Comdty"]

slope_mean = slope.rolling(252).mean()
slope_std = slope.rolling(252).std()
slope_zscore = (slope - slope_mean) / slope_std

signal_term_structure = np.tanh(slope_zscore)


# =============================================================================
# Regime Detection: When should we trust momentum?
#
# Instead of trying to classify "trending vs mean-reverting" (which is laggy),
# we look for signals that suggest a trend MIGHT be starting.
# If multiple signals agree, we increase momentum weight.
# =============================================================================

# Trigger 1: Volatility spike
# If recent vol (5 day) is higher than normal vol (20 day), something is happening
vol_5d = df["returns"].rolling(5).std()
vol_20d = df["returns"].rolling(20).std()
vol_ratio = vol_5d / vol_20d

# normalize to 0-1 range, activates when vol_ratio > 1
trigger_vol = ((vol_ratio - 1) / 0.3).clip(0, 1)


# Trigger 2: Price breakout
# If price is outside its recent range (2 std bands), a trend has likely started
ma = price.rolling(20).mean()
std = price.rolling(20).std()
upper_band = ma + 2 * std
lower_band = ma - 2 * std

# how far outside the bands (normalized)
distance_up = ((price - upper_band) / std).clip(0, 2) / 2
distance_down = ((lower_band - price) / std).clip(0, 2) / 2
trigger_breakout = np.maximum(distance_up, distance_down)


# Trigger 3: Momentum signal strength
# If the momentum signal itself is strong (far from 0), there's probably a real trend
# This has zero lag - we're using the signal to judge itself
mom_strength = signal_momentum.abs()
trigger_mom_strength = ((mom_strength - 0.5) / 0.4).clip(0, 1)


# Trigger 4: Efficiency ratio
# Are price moves directional (trending) or noisy (mean-reverting)?
# efficiency = net movement / total movement
net_move = (price - price.shift(10)).abs()
total_move = price.diff().abs().rolling(10).sum()
efficiency = net_move / total_move

trigger_efficiency = ((efficiency - 0.3) / 0.3).clip(0, 1)


# =============================================================================
# Combine triggers into a single score
# 
# Each trigger contributes to our confidence that momentum will work.
# We require the combined score to be above a threshold before increasing
# momentum weight - this means multiple triggers need to agree.
# =============================================================================

trigger_score = (
    0.30 * trigger_vol +
    0.25 * trigger_breakout +
    0.25 * trigger_mom_strength +
    0.20 * trigger_efficiency
)

# only activate when score is above threshold (need multiple triggers agreeing)
threshold = 0.4
effective_trigger = ((trigger_score - threshold) / (1 - threshold)).clip(0, 1)


# =============================================================================
# Calculate momentum weight
#
# Base case: 20% momentum, 80% term structure (term structure is more reliable)
# When triggers fire: increase momentum up to 60%
# =============================================================================

base_weight = 0.20
max_boost = 0.40

mom_weight = base_weight + max_boost * effective_trigger
mom_weight = mom_weight.clip(0.15, 0.65)


# =============================================================================
# Final blended signal
# =============================================================================

signal_dynamic = mom_weight * signal_momentum + (1 - mom_weight) * signal_term_structure


# =============================================================================
# Calculate strategy returns
# Shift signals by 1 day (we trade tomorrow based on today's signal)
# =============================================================================

df["weight_dynamic"] = signal_dynamic.shift(1)
df["weight_term_structure"] = signal_term_structure.shift(1)

df["return_dynamic"] = df["weight_dynamic"] * df["returns"]
df["return_term_structure"] = df["weight_term_structure"] * df["returns"]


# =============================================================================
# Backtest: 2020-2025
# =============================================================================

start_date = "2020-01-01"
end_date = "2025-01-31"

bt = df.loc[start_date:end_date].dropna().copy()

# cumulative returns
bt["cum_buyhold"] = (1 + bt["returns"]).cumprod()
bt["cum_term_structure"] = (1 + bt["return_term_structure"]).cumprod()
bt["cum_dynamic"] = (1 + bt["return_dynamic"]).cumprod()


# =============================================================================
# Calculate metrics
# =============================================================================

def calc_metrics(returns, name):
    """Calculate and print basic performance metrics."""
    returns = returns.dropna()
    
    total_ret = (1 + returns).prod() - 1
    years = len(returns) / 252
    ann_ret = (1 + total_ret) ** (1/years) - 1
    ann_vol = returns.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    
    cum = (1 + returns).cumprod()
    max_dd = ((cum - cum.cummax()) / cum.cummax()).min()
    
    print(f"\n{name}")
    print(f"  Total Return: {total_ret:.1%}")
    print(f"  Annual Return: {ann_ret:.1%}")
    print(f"  Annual Volatility: {ann_vol:.1%}")
    print(f"  Sharpe Ratio: {sharpe:.2f}")
    print(f"  Max Drawdown: {max_dd:.1%}")
    
    return {"total": total_ret, "annual": ann_ret, "vol": ann_vol, "sharpe": sharpe, "maxdd": max_dd}


print("=" * 50)
print("BACKTEST RESULTS: 2020 - 2025")
print("=" * 50)

metrics_bh = calc_metrics(bt["returns"], "Buy & Hold")
metrics_ts = calc_metrics(bt["return_term_structure"], "Term Structure Only")
metrics_dyn = calc_metrics(bt["return_dynamic"], "Dynamic Blend")


# =============================================================================
# Plot results
# =============================================================================

fig, axes = plt.subplots(2, 1, figsize=(12, 8))

# cumulative returns
ax1 = axes[0]
ax1.plot(bt.index, bt["cum_buyhold"], label="Buy & Hold", alpha=0.7)
ax1.plot(bt.index, bt["cum_term_structure"], label="Term Structure Only", alpha=0.7)
ax1.plot(bt.index, bt["cum_dynamic"], label="Dynamic Blend", linewidth=2, color="black")
ax1.set_ylabel("Growth of $1")
ax1.set_title("Gold Strategy Comparison (2020-2025)")
ax1.legend()
ax1.grid(True, alpha=0.3)

# momentum weight over time
ax2 = axes[1]
ax2.fill_between(bt.index, 0, mom_weight.loc[bt.index], alpha=0.5, label="Momentum Weight")
ax2.axhline(0.5, color="red", linestyle="--", alpha=0.5)
ax2.set_ylabel("Momentum Weight")
ax2.set_xlabel("Date")
ax2.set_title("How much momentum vs term structure?")
ax2.set_ylim(0, 1)
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("strategy_results.png", dpi=150)
plt.show()

print("\nPlot saved to strategy_results.png")