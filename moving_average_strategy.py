import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# -----------------------------
# Load OHLC data (hourly BTC)
# -----------------------------
price_data = pd.read_parquet("BTCUSD3600.pq")
price_data.index = price_data.index.astype("datetime64[s]")


# -----------------------------
# Create moving averages
# -----------------------------
# A moving average is the average of the last N closing prices.
# - Small N reacts faster (more sensitive, more noisy).
# - Large N reacts slower (smoother, but lags more).
fast_window_size = 10
slow_window_size = 30

fast_moving_average = price_data["close"].rolling(fast_window_size).mean()
slow_moving_average = price_data["close"].rolling(slow_window_size).mean()


# -----------------------------
# Build a simple trend-following signal
# -----------------------------
# If fast MA is above slow MA -> assume uptrend -> hold long (signal = 1)
# Else -> do nothing (signal = 0)
price_data["signal"] = np.where(fast_moving_average > slow_moving_average, 1, 0)


# -----------------------------
# Compute strategy returns
# -----------------------------
# Next-bar log return: return from this bar's close to next bar's close
price_data["return"] = np.log(price_data["close"]).diff().shift(-1)

# Strategy return: signal at time t times the return from t -> t+1
price_data["strategy_return"] = price_data["signal"] * price_data["return"]

strategy_returns = price_data["strategy_return"]


# -----------------------------
# Simple evaluation metrics
# -----------------------------
# Profit Factor = total gains / total losses
profit_factor = (
    strategy_returns[strategy_returns > 0].sum()
    / strategy_returns[strategy_returns < 0].abs().sum()
)

# Sharpe (simple) = mean / std of strategy returns
sharpe_ratio = strategy_returns.mean() / strategy_returns.std()
