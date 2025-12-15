import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def donchian_breakout(ohlc: pd.DataFrame, lookback: int) -> pd.Series:
    """
    Create a Donchian breakout position series based on close prices.

    What this returns:
      - A pandas Series of positions aligned to ohlc.index.
      - Position values are:
          +1 for long
          -1 for short
      - Early bars may be NaN until we have enough history for the rolling window.

    Trading logic:
      1) Build Donchian channels using past closes only:
           upper_channel(t) = max(close over last lookback-1 bars, ending at t-1)
           lower_channel(t) = min(close over last lookback-1 bars, ending at t-1)
      2) If close(t) > upper_channel(t): go long (+1)
      3) If close(t) < lower_channel(t): go short (-1)
      4) Otherwise: keep the previous position (forward fill)
    """
    upper_channel = ohlc["close"].rolling(lookback - 1).max().shift(1)
    lower_channel = ohlc["close"].rolling(lookback - 1).min().shift(1)

    # Start with NaN so it’s obvious we don’t know the position before we have enough data.
    breakout_position = pd.Series(np.full(len(ohlc), np.nan), index=ohlc.index)

    # Break above the channel -> long
    breakout_position.loc[ohlc["close"] > upper_channel] = 1

    # Break below the channel -> short
    breakout_position.loc[ohlc["close"] < lower_channel] = -1

    # Hold last position until a new breakout occurs
    breakout_position = breakout_position.ffill()

    return breakout_position


def optimize_donchian(ohlc: pd.DataFrame):
    """
    Find the lookback length (between 12 and 168) that maximizes Profit Factor.

    Profit Factor (PF):
      PF = (sum of positive strategy returns) / (sum of absolute value of negative strategy returns)

    Return definition:
      - Uses next-bar log return: log(close).diff().shift(-1)
      - Strategy return = position * next_bar_return
    """
    best_profit_factor = 0.0
    best_lookback_value = -1

    next_bar_log_return = np.log(ohlc["close"]).diff().shift(-1)

    for lookback_value in range(12, 169):
        position_signal = donchian_breakout(ohlc, lookback_value)
        strategy_returns = position_signal * next_bar_log_return

        positive_sum = strategy_returns[strategy_returns > 0].sum()
        negative_abs_sum = strategy_returns[strategy_returns < 0].abs().sum()
        profit_factor = positive_sum / negative_abs_sum

        if profit_factor > best_profit_factor:
            best_profit_factor = profit_factor
            best_lookback_value = lookback_value

    return best_lookback_value, best_profit_factor


def walkforward_donch(
    ohlc: pd.DataFrame,
    train_lookback: int = 24 * 365 * 4,
    train_step: int = 24 * 30,
):
    """
    Walk-forward version of the Donchian system.

    What walk-forward means here:
      - You "re-optimize" the lookback value every train_step bars.
      - Each optimization uses ONLY the prior train_lookback bars.
      - Between retraining points, you keep using the last optimized lookback.

    Returns:
      - A NumPy array of positions (same length as ohlc), with NaNs at the start.
    """
    total_bars = len(ohlc)
    walkforward_positions = np.full(total_bars, np.nan)

    active_signal_series = None
    next_retrain_bar = train_lookback

    for bar_i in range(next_retrain_bar, total_bars):
        # If we’ve reached the retrain boundary, re-optimize lookback using only past data.
        if bar_i == next_retrain_bar:
            training_slice = ohlc.iloc[bar_i - train_lookback : bar_i]
            best_lookback_value, _ = optimize_donchian(training_slice)

            # Compute full-length signal series using the chosen lookback.
            active_signal_series = donchian_breakout(ohlc, best_lookback_value)

            # Schedule next retraining point.
            next_retrain_bar += train_step

        # Use the latest signal for the current bar.
        walkforward_positions[bar_i] = active_signal_series.iloc[bar_i]

    return walkforward_positions


if __name__ == "__main__":
    df = pd.read_parquet("BTCUSD3600.pq")
    df.index = df.index.astype("datetime64[s]")
    df = df[(df.index.year >= 2016) & (df.index.year < 2020)]

    best_lookback, best_pf = optimize_donchian(df)
    print("Best lookback:", best_lookback, "Best PF:", best_pf)

    signal = donchian_breakout(df, best_lookback)
    df["next_r"] = np.log(df["close"]).diff().shift(-1)
    df["donch_r"] = df["next_r"] * signal

    plt.style.use("dark_background")
    df["donch_r"].cumsum().plot()
    plt.title("In-sample Donchian breakout (cumulative log return)")
    plt.ylabel("Cumulative Log Return")
    plt.show()
