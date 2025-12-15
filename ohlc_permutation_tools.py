import numpy as np
import pandas as pd
from typing import List, Union


def get_permutation(
    ohlc: Union[pd.DataFrame, List[pd.DataFrame]],
    start_index: int = 0,
    seed=None,
):
    """
    Create a "permuted" OHLC time series that preserves the *size and shape* of moves,
    but shuffles *when* those moves occur.

    Inputs:
      - ohlc:
          Either a single DataFrame OR a list of DataFrames.
          Each DataFrame must contain columns: open, high, low, close.
      - start_index:
          Bars before this index are kept exactly the same.
          Permutation begins at start_index + 1.
      - seed:
          Optional random seed for reproducible permutations.

    Output:
      - If input is a single DataFrame: returns a single DataFrame.
      - If input is a list of DataFrames: returns a list of DataFrames (same order).

    Big picture (plain English):
      1) Convert prices to log-prices (so differences behave like returns).
      2) Break each bar into:
           - gap return: previous close -> current open
           - intrabar offsets: open -> high, open -> low, open -> close
      3) Shuffle the gap returns separately from intrabar offsets.
      4) Rebuild the price path from the shuffled pieces.
      5) Convert log-prices back to normal prices.
    """
    assert start_index >= 0

    # If a seed is provided, the same inputs will produce the same permutation.
    np.random.seed(seed)

    # Normalize the input into a list so the logic is the same for 1 or many markets.
    if isinstance(ohlc, list):
        timestamp_index = ohlc[0].index

        # All DataFrames must share the same time index so we permute in sync.
        for market_bars in ohlc:
            assert np.all(timestamp_index == market_bars.index), "Indexes do not match"

        number_of_markets = len(ohlc)
        markets_ohlc_list = ohlc
    else:
        number_of_markets = 1
        timestamp_index = ohlc.index
        markets_ohlc_list = [ohlc]

    total_bars = len(markets_ohlc_list[0])

    # We keep bars up to start_index intact.
    # The first permuted bar is start_index + 1 because it depends on a previous close.
    first_permuted_bar = start_index + 1
    number_of_permutable_bars = total_bars - first_permuted_bar

    # Store the exact anchor bar (start_index) in log-space for each market.
    start_bar_log_ohlc = np.empty((number_of_markets, 4))

    # Store the pieces that will be shuffled (all log-space differences).
    gap_log_return = np.empty((number_of_markets, number_of_permutable_bars))      # prev close -> open
    high_from_open = np.empty((number_of_markets, number_of_permutable_bars))      # open -> high
    low_from_open = np.empty((number_of_markets, number_of_permutable_bars))       # open -> low
    close_from_open = np.empty((number_of_markets, number_of_permutable_bars))     # open -> close

    for market_index, market_ohlc in enumerate(markets_ohlc_list):
        # Convert OHLC to log-prices so differences are additive.
        log_ohlc_df = np.log(market_ohlc[["open", "high", "low", "close"]])

        # Store the anchor bar exactly.
        start_bar_log_ohlc[market_index] = log_ohlc_df.iloc[start_index].to_numpy()

        # Gap: today's open minus yesterday's close.
        gap_series = (log_ohlc_df["open"] - log_ohlc_df["close"].shift()).to_numpy()

        # Intrabar offsets relative to the open.
        high_minus_open = (log_ohlc_df["high"] - log_ohlc_df["open"]).to_numpy()
        low_minus_open = (log_ohlc_df["low"] - log_ohlc_df["open"]).to_numpy()
        close_minus_open = (log_ohlc_df["close"] - log_ohlc_df["open"]).to_numpy()

        # Keep only the region we will permute (start_index + 1 onward).
        gap_log_return[market_index] = gap_series[first_permuted_bar:]
        high_from_open[market_index] = high_minus_open[first_permuted_bar:]
        low_from_open[market_index] = low_minus_open[first_permuted_bar:]
        close_from_open[market_index] = close_minus_open[first_permuted_bar:]

    # Create indices for the permutable region.
    permutable_indices = np.arange(number_of_permutable_bars)

    # Shuffle the intrabar structure (high/low/close offsets) together.
    intrabar_shuffle_order = np.random.permutation(permutable_indices)
    high_from_open = high_from_open[:, intrabar_shuffle_order]
    low_from_open = low_from_open[:, intrabar_shuffle_order]
    close_from_open = close_from_open[:, intrabar_shuffle_order]

    # Shuffle gap returns separately.
    gap_shuffle_order = np.random.permutation(permutable_indices)
    gap_log_return = gap_log_return[:, gap_shuffle_order]

    permuted_markets = []
    for market_index, market_ohlc in enumerate(markets_ohlc_list):
        # Build permuted OHLC in log-space first.
        permuted_log_ohlc = np.zeros((total_bars, 4))

        # Copy original bars before start_index unchanged (in log-space).
        original_log_ohlc = np.log(market_ohlc[["open", "high", "low", "close"]]).to_numpy().copy()
        permuted_log_ohlc[:start_index] = original_log_ohlc[:start_index]

        # Copy the anchor bar unchanged.
        permuted_log_ohlc[start_index] = start_bar_log_ohlc[market_index]

        # Rebuild the remainder using shuffled components.
        for bar_i in range(first_permuted_bar, total_bars):
            perm_slot = bar_i - first_permuted_bar  # maps bar index -> 0..number_of_permutable_bars-1

            # Open = previous close + shuffled gap.
            permuted_log_ohlc[bar_i, 0] = permuted_log_ohlc[bar_i - 1, 3] + gap_log_return[market_index][perm_slot]

            # High/Low/Close = open + shuffled intrabar offsets.
            permuted_log_ohlc[bar_i, 1] = permuted_log_ohlc[bar_i, 0] + high_from_open[market_index][perm_slot]
            permuted_log_ohlc[bar_i, 2] = permuted_log_ohlc[bar_i, 0] + low_from_open[market_index][perm_slot]
            permuted_log_ohlc[bar_i, 3] = permuted_log_ohlc[bar_i, 0] + close_from_open[market_index][perm_slot]

        # Convert back to normal prices.
        permuted_prices = np.exp(permuted_log_ohlc)

        permuted_df = pd.DataFrame(
            permuted_prices,
            index=timestamp_index,
            columns=["open", "high", "low", "close"],
        )
        permuted_markets.append(permuted_df)

    # Match the input type: list in -> list out, single df in -> single df out.
    return permuted_markets if number_of_markets > 1 else permuted_markets[0]


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # Example: load BTC, permute it, and compare simple statistics.
    btc_real = pd.read_parquet("BTCUSD3600.pq")
    btc_real.index = btc_real.index.astype("datetime64[s]")
    btc_real = btc_real[(btc_real.index.year >= 2018) & (btc_real.index.year < 2020)]

    btc_perm = get_permutation(btc_real)

    real_log_returns = np.log(btc_real["close"]).diff()
    perm_log_returns = np.log(btc_perm["close"]).diff()

    print(f"Mean. REAL: {real_log_returns.mean():14.6f} PERM: {perm_log_returns.mean():14.6f}")
    print(f"Stdd. REAL: {real_log_returns.std():14.6f} PERM: {perm_log_returns.std():14.6f}")
    print(f"Skew. REAL: {real_log_returns.skew():14.6f} PERM: {perm_log_returns.skew():14.6f}")
    print(f"Kurt. REAL: {real_log_returns.kurt():14.6f} PERM: {perm_log_returns.kurt():14.6f}")

    plt.style.use("dark_background")
    np.log(btc_real["close"]).diff().cumsum().plot(label="Real")
    np.log(btc_perm["close"]).diff().cumsum().plot(label="Permuted")
    plt.title("BTC cumulative log returns (real vs permuted)")
    plt.ylabel("Cumulative Log Return")
    plt.legend()
    plt.show()
