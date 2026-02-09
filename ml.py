"""
Gold Trading Strategy: Term Structure Slope with ML Regime Detection

Core idea:
- Use term structure slope (linear regression through spot + GC1-GC4) as the base signal
- Train a model to predict when this signal will fail
- Scale position size based on model's confidence

The model learns from historical data: "When did the slope signal get it wrong?"
Then it uses observable features to predict future signal reliability.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from pathlib import Path

# load data
gold_etf = pd.read_excel(Path("data") / "Gold ETF.xlsx", index_col=0, parse_dates=True)
gold_futures = pd.read_excel(Path("data") / "Gold Futures.xlsx", index_col=0, parse_dates=True)
df = gold_etf.join(gold_futures, how="inner")
df["returns"] = df["IAU US Equity"].pct_change()
price = df["IAU US Equity"]

# compute spot price (IAU holds 1/50th of an ounce)
df["spot"] = df["IAU US Equity"] * 50


# =============================================================================
# BASE SIGNAL: Term Structure Slope via Linear Regression
# =============================================================================

# for each day, fit a linear regression through spot + GC1-GC4
# the slope tells us if the curve is in contango (positive) or backwardation (negative)

def calc_curve_slope(row):
    x = np.array([0, 1, 2, 3, 4])  # spot=0, GC1=1, GC2=2, GC3=3, GC4=4
    y = np.array([
        row["spot"],
        row["GC1 Comdty"],
        row["GC2 Comdty"],
        row["GC3 Comdty"],
        row["GC4 Comdty"]
    ])
    
    # simple linear regression: slope = cov(x,y) / var(x)
    slope = np.cov(x, y)[0, 1] / np.var(x)
    return slope

df["curve_slope"] = df.apply(calc_curve_slope, axis=1)

# normalize slope with 30-day rolling z-score (faster adaptation)
slope_mean = df["curve_slope"].rolling(30).mean()
slope_std = df["curve_slope"].rolling(30).std()
df["slope_zscore"] = (df["curve_slope"] - slope_mean) / slope_std

# base signal: tanh squashes to (-1, 1)
# negative z-score (backwardation relative to recent) -> go long
# positive z-score (contango relative to recent) -> go short
df["signal_base"] = -np.tanh(df["slope_zscore"])

# base strategy returns (for calculating target and comparison)
df["weight_base"] = df["signal_base"].shift(1)
df["return_base"] = df["weight_base"] * df["returns"]


# =============================================================================
# TARGET VARIABLE: Did the base signal get it right over next 20 days?
# =============================================================================

# forward 20-day return of the underlying
df["forward_20d_return"] = df["returns"].rolling(20).apply(
    lambda x: (1 + x).prod() - 1, raw=False
).shift(-20)

# target = signal × forward return
# positive means the signal was correct (we made money)
# negative means the signal was wrong (we lost money)
df["target"] = df["signal_base"] * df["forward_20d_return"]


# =============================================================================
# FEATURES: What can we observe today that predicts signal reliability?
# =============================================================================

# feature 1: volatility ratio (short vs long)
# high ratio means market is unstable, signals less reliable
vol_5 = df["returns"].rolling(5).std()
vol_20 = df["returns"].rolling(20).std()
vol_60 = df["returns"].rolling(60).std()
df["f_vol_ratio"] = vol_5 / vol_20

# feature 2: efficiency ratio (trend vs chop)
# high efficiency means trending market, mean reversion signals may fail
net_move = (price - price.shift(20)).abs()
total_move = price.diff().abs().rolling(20).sum()
df["f_efficiency"] = net_move / total_move

# feature 3: recent base signal performance
# if the signal has been failing recently, conditions might still be bad
df["f_recent_perf"] = df["return_base"].rolling(40).sum()

# feature 4: z-score persistence
# if z-score has been extreme for a while without reverting, baseline may be stale
df["f_zscore_persist"] = df["slope_zscore"].abs().rolling(20).mean()

# feature 5: return autocorrelation
# positive autocorr = trending, negative = mean reverting
df["f_autocorr"] = df["returns"].rolling(20).apply(
    lambda x: pd.Series(x).autocorr(lag=1), raw=False
)

# feature 6: curve curvature (is the term structure non-linear?)
# curvature = middle contracts vs endpoints
df["f_curvature"] = (
    (df["GC2 Comdty"] + df["GC3 Comdty"]) / 2 -
    (df["GC1 Comdty"] + df["GC4 Comdty"]) / 2
) / df["GC1 Comdty"]

feature_cols = [
    "f_vol_ratio",
    "f_efficiency", 
    "f_recent_perf",
    "f_zscore_persist",
    "f_autocorr",
    "f_curvature"
]


# =============================================================================
# TRAIN / TEST SPLIT
# =============================================================================

# prepare modeling dataframe
model_df = df[feature_cols + ["target", "signal_base", "returns"]].copy()
model_df = model_df.dropna()

# train: everything before 2020
# test: 2020 onwards (out of sample)
train_end = "2019-12-31"
train = model_df.loc[:train_end].copy()
test = model_df.loc[train_end:].copy()

print("training period: " + str(train.index[0].date()) + " to " + str(train.index[-1].date()))
print("testing period: " + str(test.index[0].date()) + " to " + str(test.index[-1].date()))
print("training samples: " + str(len(train)))
print("testing samples: " + str(len(test)))


# =============================================================================
# TRAIN MODEL
# =============================================================================

X_train = train[feature_cols]
y_train = train["target"]
X_test = test[feature_cols]
y_test = test["target"]

# scale features using training data only (no leakage)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ridge regression to predict target (expected signal performance)
model = Ridge(alpha=1.0)
model.fit(X_train_scaled, y_train)

# feature importance
print("")
print("feature importance (what predicts signal success):")
for name, coef in sorted(zip(feature_cols, model.coef_), key=lambda x: abs(x[1]), reverse=True):
    direction = "signal works better" if coef > 0 else "signal works worse"
    print("  " + name + ": " + str(round(coef, 4)) + " (" + direction + ")")


# =============================================================================
# GENERATE CONFIDENCE SCORES
# =============================================================================

# predict expected signal performance
train_pred = model.predict(X_train_scaled)
test_pred = model.predict(X_test_scaled)

# convert predictions to confidence (alpha)
# higher predicted performance -> higher confidence
# use training data to set the scaling (no leakage)
pred_10 = np.percentile(train_pred, 10)
pred_90 = np.percentile(train_pred, 90)

def pred_to_confidence(pred, p10, p90):
    # scale predictions to 0-1 range based on training percentiles
    raw = (pred - p10) / (p90 - p10)
    # floor at 0.3, cap at 1.0
    return np.clip(raw, 0.3, 1.0)

train["confidence"] = pred_to_confidence(train_pred, pred_10, pred_90)
test["confidence"] = pred_to_confidence(test_pred, pred_10, pred_90)


# =============================================================================
# FINAL SIGNAL: base signal × confidence
# =============================================================================

train["signal_ml"] = train["signal_base"] * train["confidence"]
test["signal_ml"] = test["signal_base"] * test["confidence"]

# calculate strategy returns
train["weight_ml"] = train["signal_ml"].shift(1)
train["return_ml"] = train["weight_ml"] * train["returns"]
train["weight_base"] = train["signal_base"].shift(1)
train["return_base"] = train["weight_base"] * train["returns"]

test["weight_ml"] = test["signal_ml"].shift(1)
test["return_ml"] = test["weight_ml"] * test["returns"]
test["weight_base"] = test["signal_base"].shift(1)
test["return_base"] = test["weight_base"] * test["returns"]


# =============================================================================
# METRICS
# =============================================================================

def calc_metrics(returns):
    returns = returns.dropna()
    if len(returns) == 0:
        return None
    
    total = (1 + returns).prod() - 1
    years = len(returns) / 252
    ann_ret = (1 + total) ** (1 / years) - 1
    ann_vol = returns.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    
    cum = (1 + returns).cumprod()
    maxdd = ((cum - cum.cummax()) / cum.cummax()).min()
    
    return {
        "total_return": total,
        "annual_return": ann_ret,
        "annual_vol": ann_vol,
        "sharpe": sharpe,
        "max_dd": maxdd
    }

print("")
print("=" * 50)
print("OUT OF SAMPLE RESULTS (2020-2025)")
print("=" * 50)

# buy and hold
metrics_bh = calc_metrics(test["returns"])
print("")
print("buy and hold:")
print("  total return: " + str(round(metrics_bh["total_return"] * 100, 2)) + "%")
print("  annual return: " + str(round(metrics_bh["annual_return"] * 100, 2)) + "%")
print("  annual volatility: " + str(round(metrics_bh["annual_vol"] * 100, 2)) + "%")
print("  sharpe ratio: " + str(round(metrics_bh["sharpe"], 2)))
print("  max drawdown: " + str(round(metrics_bh["max_dd"] * 100, 2)) + "%")

# base signal only
metrics_base = calc_metrics(test["return_base"])
print("")
print("term structure slope only:")
print("  total return: " + str(round(metrics_base["total_return"] * 100, 2)) + "%")
print("  annual return: " + str(round(metrics_base["annual_return"] * 100, 2)) + "%")
print("  annual volatility: " + str(round(metrics_base["annual_vol"] * 100, 2)) + "%")
print("  sharpe ratio: " + str(round(metrics_base["sharpe"], 2)))
print("  max drawdown: " + str(round(metrics_base["max_dd"] * 100, 2)) + "%")

# ml regime detection
metrics_ml = calc_metrics(test["return_ml"])
print("")
print("term structure + ml regime detection:")
print("  total return: " + str(round(metrics_ml["total_return"] * 100, 2)) + "%")
print("  annual return: " + str(round(metrics_ml["annual_return"] * 100, 2)) + "%")
print("  annual volatility: " + str(round(metrics_ml["annual_vol"] * 100, 2)) + "%")
print("  sharpe ratio: " + str(round(metrics_ml["sharpe"], 2)))
print("  max drawdown: " + str(round(metrics_ml["max_dd"] * 100, 2)) + "%")


# =============================================================================
# VISUALIZATIONS
# =============================================================================

# cumulative returns
test["cum_bh"] = (1 + test["returns"]).cumprod()
test["cum_base"] = (1 + test["return_base"]).cumprod()
test["cum_ml"] = (1 + test["return_ml"]).cumprod()

fig, axes = plt.subplots(3, 1, figsize=(12, 10))

# plot 1: cumulative returns comparison
ax1 = axes[0]
ax1.plot(test.index, test["cum_bh"], label="Buy & Hold", alpha=0.7)
ax1.plot(test.index, test["cum_base"], label="Term Structure Only", alpha=0.7)
ax1.plot(test.index, test["cum_ml"], label="TS + ML Regime Detection", linewidth=2, color="black")
ax1.set_ylabel("Growth of $1")
ax1.set_title("Strategy Comparison (Out of Sample: 2020-2025)")
ax1.legend()
ax1.grid(True, alpha=0.3)

# plot 2: confidence over time
ax2 = axes[1]
ax2.fill_between(test.index, 0.3, test["confidence"], alpha=0.5, color="steelblue")
ax2.plot(test.index, test["confidence"], color="steelblue", linewidth=0.5)
ax2.axhline(0.65, color="red", linestyle="--", alpha=0.5, label="Mean confidence")
ax2.set_ylabel("Confidence (α)")
ax2.set_title("ML Confidence: When to Trust the Signal")
ax2.set_ylim(0, 1.1)
ax2.legend()
ax2.grid(True, alpha=0.3)

# plot 3: drawdown comparison
cum_bh = test["cum_bh"]
cum_ml = test["cum_ml"]
dd_bh = (cum_bh - cum_bh.cummax()) / cum_bh.cummax()
dd_ml = (cum_ml - cum_ml.cummax()) / cum_ml.cummax()

ax3 = axes[2]
ax3.fill_between(test.index, dd_bh, 0, alpha=0.5, label="Buy & Hold", color="gray")
ax3.fill_between(test.index, dd_ml, 0, alpha=0.5, label="TS + ML Regime", color="steelblue")
ax3.set_ylabel("Drawdown")
ax3.set_xlabel("Date")
ax3.set_title("Drawdown Comparison")
ax3.legend()
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("ml_regime_strategy.png", dpi=150)
plt.show()

print("")
print("visualization saved to ml_regime_strategy.png")