import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# =============================================================================
# LOAD DATA AND COMPUTE STRATEGY
# =============================================================================

gold_etf_df = pd.read_excel(Path("data") / "Gold ETF.xlsx", index_col=0, parse_dates=True)
gold_futures_df = pd.read_excel(Path("data") / "Gold Futures.xlsx", index_col=0, parse_dates=True)

df = gold_etf_df.join(gold_futures_df, how="inner")
df.index.name = "date"

# price momentum signal (20-day return normalized by 60-day rolling std)
trading_days = 251
df["price_mom"] = df["IAU US Equity"].pct_change(20)
mom_std = df["price_mom"].rolling(window=60).std()
df["signal"] = np.tanh(df["price_mom"] / mom_std)

df["iau_return"] = df["IAU US Equity"].pct_change()
df["weight"] = df["signal"].shift(1)
df["strategy_return"] = df["weight"] * df["iau_return"]

# backtest period
backtest_start = "2014-01-01"
backtest_end = "2017-12-31"
bt = df.loc[backtest_start:backtest_end].dropna().copy()

strat_ret = bt["strategy_return"]
bh_ret = bt["iau_return"]

# =============================================================================
# CORE METRICS
# =============================================================================

def calc_metrics(returns, name="Strategy"):
    total_return = (1 + returns).prod() - 1
    n_years = len(returns) / trading_days
    ann_return = (1 + total_return) ** (1 / n_years) - 1
    ann_vol = returns.std() * np.sqrt(trading_days)
    sharpe = ann_return / ann_vol

    cum = (1 + returns).cumprod()
    rolling_max = cum.cummax()
    drawdown = (cum - rolling_max) / rolling_max
    max_dd = drawdown.min()

    # calmar ratio
    calmar = ann_return / abs(max_dd) if max_dd != 0 else 0

    # sortino ratio (downside deviation)
    downside = returns[returns < 0].std() * np.sqrt(trading_days)
    sortino = ann_return / downside if downside > 0 else 0

    return {
        "name": name,
        "total_return": total_return,
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_dd": max_dd,
        "calmar": calmar
    }

strat_metrics = calc_metrics(strat_ret, "Strategy")
bh_metrics = calc_metrics(bh_ret, "Buy & Hold")

# =============================================================================
# DIAGNOSTIC METRICS
# =============================================================================

# win/loss analysis
wins = strat_ret[strat_ret > 0]
losses = strat_ret[strat_ret < 0]
win_rate = len(wins) / len(strat_ret)
avg_win = wins.mean() if len(wins) > 0 else 0
avg_loss = losses.mean() if len(losses) > 0 else 0
win_loss_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else 0
profit_factor = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else 0

# best/worst days
best_day = strat_ret.max()
worst_day = strat_ret.min()
best_day_date = strat_ret.idxmax()
worst_day_date = strat_ret.idxmin()

# monthly returns
bt["month"] = bt.index.to_period("M")
monthly_ret = bt.groupby("month")["strategy_return"].apply(lambda x: (1 + x).prod() - 1)
monthly_bh = bt.groupby("month")["iau_return"].apply(lambda x: (1 + x).prod() - 1)
best_month = monthly_ret.max()
worst_month = monthly_ret.min()
pct_positive_months = (monthly_ret > 0).sum() / len(monthly_ret)

# up/down market capture
up_market_days = bh_ret > 0
down_market_days = bh_ret < 0
up_capture = strat_ret[up_market_days].mean() / bh_ret[up_market_days].mean() if bh_ret[up_market_days].mean() != 0 else 0
down_capture = strat_ret[down_market_days].mean() / bh_ret[down_market_days].mean() if bh_ret[down_market_days].mean() != 0 else 0

# correlation with benchmark
correlation = strat_ret.corr(bh_ret)

# average absolute weight (position sizing)
avg_weight = bt["weight"].abs().mean()
avg_long_weight = bt["weight"][bt["weight"] > 0].mean()
avg_short_weight = bt["weight"][bt["weight"] < 0].mean()
pct_long = (bt["weight"] > 0).sum() / len(bt)
pct_short = (bt["weight"] < 0).sum() / len(bt)

# drawdown duration
cum_strat = (1 + strat_ret).cumprod()
rolling_max_strat = cum_strat.cummax()
in_drawdown = cum_strat < rolling_max_strat
drawdown_periods = in_drawdown.astype(int).groupby((~in_drawdown).cumsum()).sum()
max_dd_duration = drawdown_periods.max()

# =============================================================================
# PRINT RESULTS
# =============================================================================

print("\n" + "=" * 60)
print("PRICE MOMENTUM (20d) STRATEGY DIAGNOSTIC ANALYSIS (2011-2013)")
print("=" * 60)

print("\n--- CORE METRICS ---")
print(f"{'Metric':<25} {'Strategy':>15} {'Buy & Hold':>15}")
print("-" * 55)
print(f"{'Total Return':<25} {strat_metrics['total_return']:>14.2%} {bh_metrics['total_return']:>14.2%}")
print(f"{'Annualized Return':<25} {strat_metrics['ann_return']:>14.2%} {bh_metrics['ann_return']:>14.2%}")
print(f"{'Annualized Volatility':<25} {strat_metrics['ann_vol']:>14.2%} {bh_metrics['ann_vol']:>14.2%}")
print(f"{'Sharpe Ratio':<25} {strat_metrics['sharpe']:>15.2f} {bh_metrics['sharpe']:>15.2f}")
print(f"{'Sortino Ratio':<25} {strat_metrics['sortino']:>15.2f} {bh_metrics['sortino']:>15.2f}")
print(f"{'Max Drawdown':<25} {strat_metrics['max_dd']:>14.2%} {bh_metrics['max_dd']:>14.2%}")
print(f"{'Calmar Ratio':<25} {strat_metrics['calmar']:>15.2f} {bh_metrics['calmar']:>15.2f}")

print("\n--- WIN/LOSS ANALYSIS ---")
print(f"{'Win Rate':<25} {win_rate:>14.2%}")
print(f"{'Average Win':<25} {avg_win:>14.4%}")
print(f"{'Average Loss':<25} {avg_loss:>14.4%}")
print(f"{'Win/Loss Ratio':<25} {win_loss_ratio:>15.2f}")
print(f"{'Profit Factor':<25} {profit_factor:>15.2f}")

print("\n--- EXTREME DAYS ---")
print(f"{'Best Day':<25} {best_day:>14.2%}  ({best_day_date.strftime('%Y-%m-%d')})")
print(f"{'Worst Day':<25} {worst_day:>14.2%}  ({worst_day_date.strftime('%Y-%m-%d')})")

print("\n--- MONTHLY ANALYSIS ---")
print(f"{'Best Month':<25} {best_month:>14.2%}")
print(f"{'Worst Month':<25} {worst_month:>14.2%}")
print(f"{'% Positive Months':<25} {pct_positive_months:>14.2%}")

print("\n--- MARKET CAPTURE ---")
print(f"{'Up Capture Ratio':<25} {up_capture:>15.2f}")
print(f"{'Down Capture Ratio':<25} {down_capture:>15.2f}")
print(f"{'Correlation w/ B&H':<25} {correlation:>15.2f}")

print("\n--- POSITION ANALYSIS ---")
print(f"{'Avg Absolute Weight':<25} {avg_weight:>15.2f}")
print(f"{'Avg Long Weight':<25} {avg_long_weight:>15.2f}")
print(f"{'Avg Short Weight':<25} {avg_short_weight:>15.2f}")
print(f"{'% Days Long':<25} {pct_long:>14.2%}")
print(f"{'% Days Short':<25} {pct_short:>14.2%}")

print("\n--- DRAWDOWN ANALYSIS ---")
print(f"{'Max Drawdown Duration':<25} {max_dd_duration:>12} days")

print("=" * 60)

# =============================================================================
# PLOTS
# =============================================================================

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Cumulative Returns
ax1 = axes[0, 0]
cum_strat = (1 + strat_ret).cumprod()
cum_bh = (1 + bh_ret).cumprod()
ax1.plot(cum_strat.index, cum_strat, label="Strategy", linewidth=1.5)
ax1.plot(cum_bh.index, cum_bh, label="Buy & Hold", linewidth=1.5)
ax1.set_title("Cumulative Returns")
ax1.set_ylabel("Growth of $1")
ax1.legend()
ax1.grid(True, alpha=0.3)

# 2. Rolling 60-day Sharpe
ax2 = axes[0, 1]
rolling_sharpe = strat_ret.rolling(60).mean() / strat_ret.rolling(60).std() * np.sqrt(trading_days)
ax2.plot(rolling_sharpe.index, rolling_sharpe, linewidth=1, color="purple")
ax2.axhline(y=0, color="black", linestyle="--", linewidth=0.5)
ax2.set_title("Rolling 60-Day Sharpe Ratio")
ax2.set_ylabel("Sharpe")
ax2.grid(True, alpha=0.3)

# 3. Drawdown
ax3 = axes[1, 0]
drawdown_strat = (cum_strat - cum_strat.cummax()) / cum_strat.cummax()
drawdown_bh = (cum_bh - cum_bh.cummax()) / cum_bh.cummax()
ax3.fill_between(drawdown_strat.index, drawdown_strat, 0, alpha=0.5, label="Strategy")
ax3.fill_between(drawdown_bh.index, drawdown_bh, 0, alpha=0.5, label="Buy & Hold")
ax3.set_title("Drawdown")
ax3.set_ylabel("Drawdown %")
ax3.legend()
ax3.grid(True, alpha=0.3)

# 4. Signal Distribution
ax4 = axes[1, 1]
ax4.hist(bt["weight"], bins=50, edgecolor="black", alpha=0.7)
ax4.axvline(x=0, color="red", linestyle="--", linewidth=1)
ax4.set_title("Signal/Weight Distribution")
ax4.set_xlabel("Weight")
ax4.set_ylabel("Frequency")
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# =============================================================================
# MONTHLY RETURNS HEATMAP
# =============================================================================

bt["year"] = bt.index.year
bt["month_num"] = bt.index.month
monthly_pivot = bt.groupby(["year", "month_num"])["strategy_return"].apply(
    lambda x: (1 + x).prod() - 1
).unstack()

fig2, ax = plt.subplots(figsize=(12, 4))
im = ax.imshow(monthly_pivot.values, cmap="RdYlGn", aspect="auto", vmin=-0.1, vmax=0.1)
ax.set_xticks(range(12))
ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
ax.set_yticks(range(len(monthly_pivot.index)))
ax.set_yticklabels(monthly_pivot.index)
ax.set_title("Monthly Returns Heatmap")
plt.colorbar(im, ax=ax, label="Return")

for i in range(len(monthly_pivot.index)):
    for j in range(12):
        val = monthly_pivot.iloc[i, j] if not pd.isna(monthly_pivot.iloc[i, j]) else 0
        ax.text(j, i, f"{val:.1%}", ha="center", va="center", fontsize=8)

plt.tight_layout()
plt.show()
