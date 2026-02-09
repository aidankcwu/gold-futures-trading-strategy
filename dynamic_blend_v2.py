import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# =============================================================================
# LOAD DATA
# =============================================================================

gold_etf_df = pd.read_excel(Path("data") / "Gold ETF.xlsx", index_col=0, parse_dates=True)
gold_futures_df = pd.read_excel(Path("data") / "Gold Futures.xlsx", index_col=0, parse_dates=True)

df = gold_etf_df.join(gold_futures_df, how="inner")
df.index.name = "date"
df["iau_return"] = df["IAU US Equity"].pct_change()
price = df["IAU US Equity"]
trading_days = 251

# =============================================================================
# BASE SIGNALS
# =============================================================================

# Momentum
df["price_mom"] = price.pct_change(20)
mom_std = df["price_mom"].rolling(window=60).std()
df["signal_momentum"] = np.tanh(df["price_mom"] / mom_std)

# Term Structure
df["slope"] = -((df["GC4 Comdty"] - df["GC1 Comdty"]) / df["GC1 Comdty"])
rolling_mean = df["slope"].rolling(window=trading_days).mean()
rolling_std = df["slope"].rolling(window=trading_days).std()
z_score = (df["slope"] - rolling_mean) / rolling_std
df["signal_term_structure"] = np.tanh(z_score)

# =============================================================================
# IMPROVED DYNAMIC BLEND: "Momentum as Insurance"
#
# Philosophy:
# - Term Structure is the PRIMARY signal (works most of the time)
# - Momentum is INSURANCE (only activated during clear trends)
# - Use multiple HIGH-CONFIDENCE triggers to activate momentum
# - Keep momentum weight LOW unless multiple signals agree
# =============================================================================

# --- Trigger 1: Volatility Spike (fastest signal) ---
# Short-term vol vs medium-term vol
vol_5 = df["iau_return"].rolling(5).std()
vol_20 = df["iau_return"].rolling(20).std()
vol_60 = df["iau_return"].rolling(60).std()

# Vol expanding rapidly (5d vs 20d)
vol_spike_fast = vol_5 / vol_20
trigger_vol_fast = ((vol_spike_fast - 1) / 0.3).clip(0, 1)  # Activates when vol_5 > vol_20

# Vol elevated (20d vs 60d) - confirms it's not just noise
vol_spike_slow = vol_20 / vol_60
trigger_vol_confirm = ((vol_spike_slow - 1) / 0.2).clip(0, 1)

# Combined vol trigger: need BOTH fast spike AND confirmation
trigger_vol = (trigger_vol_fast * trigger_vol_confirm).clip(0, 1)

# --- Trigger 2: Price Breakout ---
ma_20 = price.rolling(20).mean()
std_20 = price.rolling(20).std()
upper_band = ma_20 + 2.0 * std_20
lower_band = ma_20 - 2.0 * std_20

# How far outside the band?
breakout_up = ((price - upper_band) / std_20).clip(0, 2) / 2  # 0 to 1
breakout_down = ((lower_band - price) / std_20).clip(0, 2) / 2  # 0 to 1
trigger_breakout = np.maximum(breakout_up, breakout_down)

# --- Trigger 3: Momentum Signal Strength ---
# Only trust momentum when its signal is STRONG
mom_strength = df["signal_momentum"].abs()
trigger_mom_strong = ((mom_strength - 0.5) / 0.4).clip(0, 1)  # Activates when |signal| > 0.5

# --- Trigger 4: Efficiency Ratio (trend clarity) ---
net_move = (price - price.shift(10)).abs()
total_move = price.diff().abs().rolling(10).sum()
efficiency = net_move / total_move
trigger_efficiency = ((efficiency - 0.3) / 0.3).clip(0, 1)  # Activates when eff > 0.3

# =============================================================================
# COMBINE TRIGGERS
# =============================================================================

# Individual trigger weights
w_vol = 0.30
w_breakout = 0.25
w_mom_strong = 0.25
w_efficiency = 0.20

# Combined trigger score (0 to 1)
trigger_score = (
    w_vol * trigger_vol +
    w_breakout * trigger_breakout +
    w_mom_strong * trigger_mom_strong +
    w_efficiency * trigger_efficiency
)

# =============================================================================
# MOMENTUM WEIGHT CALCULATION
#
# Key insight: Use momentum SPARINGLY
# - Base weight: 20% (always some insurance)
# - Maximum weight: 60% (never fully trust momentum)
# - Only increase when MULTIPLE triggers agree
# =============================================================================

base_mom_weight = 0.20
max_mom_boost = 0.40  # Can add up to 40% more

# Require trigger_score > 0.4 before adding momentum
# This ensures multiple signals must agree
trigger_threshold = 0.4
effective_trigger = ((trigger_score - trigger_threshold) / (1 - trigger_threshold)).clip(0, 1)

# Final momentum weight
df["mom_weight_v2"] = base_mom_weight + max_mom_boost * effective_trigger
df["mom_weight_v2"] = df["mom_weight_v2"].clip(0.15, 0.65)

# Blended signal
df["signal_dynamic_v2"] = (
    df["mom_weight_v2"] * df["signal_momentum"] +
    (1 - df["mom_weight_v2"]) * df["signal_term_structure"]
)

# =============================================================================
# ALSO TEST: Even more conservative version
# =============================================================================

# Ultra-conservative: 15% base, max 50%, higher threshold
base_mom_conservative = 0.15
max_boost_conservative = 0.35
threshold_conservative = 0.5

effective_trigger_cons = ((trigger_score - threshold_conservative) / (1 - threshold_conservative)).clip(0, 1)
df["mom_weight_conservative"] = base_mom_conservative + max_boost_conservative * effective_trigger_cons

df["signal_conservative"] = (
    df["mom_weight_conservative"] * df["signal_momentum"] +
    (1 - df["mom_weight_conservative"]) * df["signal_term_structure"]
)

# =============================================================================
# COMPARE ALL VERSIONS
# =============================================================================

# Original Dynamic Blend (for comparison)
vol_ratio = df["iau_return"].rolling(5).std() / df["iau_return"].rolling(20).std()
vol_expanding = ((vol_ratio - 1) / 0.3).clip(0, 1)
breakout_orig = ((price > upper_band) | (price < lower_band)).astype(float)
df["mom_weight_orig"] = (0.35 + 0.35 * vol_expanding + 0.20 * breakout_orig).clip(0.2, 0.8)

df["signal_dynamic_orig"] = (
    df["mom_weight_orig"] * df["signal_momentum"] +
    (1 - df["mom_weight_orig"]) * df["signal_term_structure"]
)

# Compute returns
strategies = {
    "Term Structure": "signal_term_structure",
    "Dynamic (Original)": "signal_dynamic_orig",
    "Dynamic V2": "signal_dynamic_v2",
    "Conservative": "signal_conservative",
}

for name, col in strategies.items():
    df[f"return_{col}"] = df[col].shift(1) * df["iau_return"]

# =============================================================================
# METRICS
# =============================================================================

def calc_metrics(returns):
    returns = returns.dropna()
    if len(returns) == 0:
        return {"sharpe": 0, "ret": 0, "vol": 0, "dd": 0}
    total_return = (1 + returns).prod() - 1
    n_years = len(returns) / trading_days
    ann_return = (1 + total_return) ** (1 / n_years) - 1
    ann_vol = returns.std() * np.sqrt(trading_days)
    sharpe = ann_return / ann_vol if ann_vol > 0 else 0
    cum = (1 + returns).cumprod()
    max_dd = ((cum - cum.cummax()) / cum.cummax()).min()
    return {"sharpe": sharpe, "ret": ann_return, "vol": ann_vol, "dd": max_dd}

periods = [
    ("2020", "2020-01-01", "2020-12-31"),
    ("2021", "2021-01-01", "2021-12-31"),
    ("2022-23", "2022-01-01", "2023-12-31"),
    ("Full", "2020-01-01", "2025-09-15"),
]

print("\n" + "=" * 95)
print("IMPROVED DYNAMIC BLEND COMPARISON (2020-2025)")
print("=" * 95)
print(f"{'Strategy':<22} {'2020':>10} {'2021':>10} {'2022-23':>10} {'Full':>10} {'Max DD':>10}")
print("-" * 95)

for name, col in strategies.items():
    results = []
    for period_name, start, end in periods:
        r = calc_metrics(df.loc[start:end, f"return_{col}"])
        results.append(r["sharpe"])

    full_dd = calc_metrics(df.loc["2020-01-01":"2025-09-15", f"return_{col}"])["dd"]

    print(f"{name:<22} {results[0]:>10.2f} {results[1]:>10.2f} {results[2]:>10.2f} {results[3]:>10.2f} {full_dd:>9.1%}")

print("=" * 95)

# =============================================================================
# ANALYZE MOMENTUM WEIGHT DISTRIBUTION
# =============================================================================

print("\n" + "=" * 60)
print("MOMENTUM WEIGHT DISTRIBUTION")
print("=" * 60)

for version, col in [("Original", "mom_weight_orig"),
                      ("V2", "mom_weight_v2"),
                      ("Conservative", "mom_weight_conservative")]:
    weights = df.loc["2020-01-01":"2025-09-15", col].dropna()
    print(f"\n{version}:")
    print(f"  Mean:   {weights.mean():.2f}")
    print(f"  Median: {weights.median():.2f}")
    print(f"  Std:    {weights.std():.2f}")
    print(f"  Min:    {weights.min():.2f}")
    print(f"  Max:    {weights.max():.2f}")
    print(f"  % > 0.5 (majority momentum): {(weights > 0.5).mean():.1%}")
    print(f"  % < 0.3 (heavy term struct): {(weights < 0.3).mean():.1%}")

# =============================================================================
# WHEN DOES MOMENTUM GET HIGH WEIGHT?
# =============================================================================

print("\n" + "=" * 60)
print("WHEN IS MOMENTUM WEIGHT HIGH? (V2 > 0.5)")
print("=" * 60)

high_mom_periods = df[df["mom_weight_v2"] > 0.5].copy()

if len(high_mom_periods) > 0:
    # Group by year-month
    high_mom_periods["year_month"] = high_mom_periods.index.to_period("M")
    monthly_counts = high_mom_periods.groupby("year_month").size()
    
    print("\nMonths with high momentum weight (>50%):")
    for ym, count in monthly_counts.items():
        if count > 5:  # At least 5 days
            print(f"  {ym}: {count} days")

# =============================================================================
# PLOT
# =============================================================================

bt = df.loc["2020-01-01":"2025-09-15"].dropna()

fig, axes = plt.subplots(3, 1, figsize=(14, 12))

# 1. Cumulative Returns
ax1 = axes[0]
ax1.plot(bt.index, (1 + bt["return_signal_term_structure"]).cumprod(), 
         label="Term Structure", linewidth=2, alpha=0.8)
ax1.plot(bt.index, (1 + bt["return_signal_dynamic_orig"]).cumprod(), 
         label="Dynamic (Original)", linewidth=2, alpha=0.8)
ax1.plot(bt.index, (1 + bt["return_signal_dynamic_v2"]).cumprod(), 
         label="Dynamic V2", linewidth=2.5, color="black")
ax1.plot(bt.index, (1 + bt["return_signal_conservative"]).cumprod(), 
         label="Conservative", linewidth=2, linestyle="--")

ax1.set_title("Improved Dynamic Blend Comparison (2020-2025)")
ax1.set_ylabel("Growth of $1")
ax1.legend(loc="upper left")
ax1.grid(True, alpha=0.3)

# 2. Momentum Weights Over Time
ax2 = axes[1]
ax2.plot(bt.index, bt["mom_weight_orig"], label="Original", alpha=0.7, linewidth=1)
ax2.plot(bt.index, bt["mom_weight_v2"], label="V2", alpha=0.9, linewidth=1.5)
ax2.plot(bt.index, bt["mom_weight_conservative"], label="Conservative", alpha=0.7, linewidth=1, linestyle="--")
ax2.axhline(0.5, color="red", linestyle="--", alpha=0.5, label="50% threshold")
ax2.fill_between(bt.index, 0, 1, where=(bt["mom_weight_v2"] > 0.5), alpha=0.2, color="orange", label="High Mom")
ax2.set_title("Momentum Weight Over Time")
ax2.set_ylabel("Momentum Weight")
ax2.set_ylim(0, 1)
ax2.legend(loc="upper right")
ax2.grid(True, alpha=0.3)

# 3. Trigger Components (V2)
ax3 = axes[2]
ax3.plot(bt.index, trigger_vol.loc[bt.index], label="Vol Trigger", alpha=0.7)
ax3.plot(bt.index, trigger_breakout.loc[bt.index], label="Breakout Trigger", alpha=0.7)
ax3.plot(bt.index, trigger_mom_strong.loc[bt.index], label="Mom Strength Trigger", alpha=0.7)
ax3.plot(bt.index, trigger_efficiency.loc[bt.index], label="Efficiency Trigger", alpha=0.7)
ax3.plot(bt.index, trigger_score.loc[bt.index], label="Combined Score", color="black", linewidth=2)
ax3.axhline(0.4, color="red", linestyle="--", alpha=0.5, label="Activation Threshold")
ax3.set_title("Trigger Components (V2)")
ax3.set_ylabel("Trigger Value [0-1]")
ax3.set_xlabel("Date")
ax3.legend(loc="upper right")
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("improved_dynamic_blend.png", dpi=150, bbox_inches="tight")
plt.show()