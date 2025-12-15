import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from ohlc_permutation_tools import get_permutation
from donchian_breakout_strategy import walkforward_donch


# -----------------------------
# Load and prepare data
# -----------------------------
price_data = pd.read_parquet("BTCUSD3600.pq")
price_data.index = price_data.index.astype("datetime64[s]")

# Keep a broad range so the walk-forward has both training and forward periods.
price_data = price_data[(price_data.index.year >= 2016) & (price_data.index.year < 2021)]

# Next-bar log return so signals at time t apply to return t -> t+1
price_data["r"] = np.log(price_data["close"]).diff().shift(-1)


# -----------------------------
# Compute real walk-forward performance
# -----------------------------
training_window_bars = 24 * 365 * 4  # ~4 years of hourly bars

price_data["donch_wf_signal"] = walkforward_donch(price_data, train_lookback=training_window_bars)

real_strategy_returns = price_data["donch_wf_signal"] * price_data["r"]
real_wf_profit_factor = (
    real_strategy_returns[real_strategy_returns > 0].sum()
    / real_strategy_returns[real_strategy_returns < 0].abs().sum()
)


# -----------------------------
# Walk-forward MCPT
# -----------------------------
# We permute the path after the initial training window, then re-run walk-forward.
number_of_permutations = 200
count_permutations_beating_real = 1
permutation_profit_factors = []

print("Walkforward MCPT")
for permutation_id in tqdm(range(1, number_of_permutations)):
    permuted_walkforward_series = get_permutation(price_data, start_index=training_window_bars)

    permuted_walkforward_series["r"] = np.log(permuted_walkforward_series["close"]).diff().shift(-1)

    permuted_signal = walkforward_donch(permuted_walkforward_series, train_lookback=training_window_bars)

    permuted_returns = permuted_walkforward_series["r"] * permuted_signal
    permuted_pf = permuted_returns[permuted_returns > 0].sum() / permuted_returns[permuted_returns < 0].abs().sum()

    if permuted_pf >= real_wf_profit_factor:
        count_permutations_beating_real += 1

    permutation_profit_factors.append(permuted_pf)

walkforward_mcpt_pval = count_permutations_beating_real / number_of_permutations
print(f"Walkforward MCPT P-Value: {walkforward_mcpt_pval}")


# -----------------------------
# Plot the permutation distribution
# -----------------------------
plt.style.use("dark_background")
pd.Series(permutation_profit_factors).hist(label="Permutations")
plt.axvline(real_wf_profit_factor, label="Real")
plt.xlabel("Profit Factor")
plt.title(f"Walkforward MCPT. P-Value: {walkforward_mcpt_pval}")
plt.grid(False)
plt.legend()
plt.show()
