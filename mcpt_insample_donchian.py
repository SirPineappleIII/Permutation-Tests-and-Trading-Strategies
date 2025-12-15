import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from donchian_breakout_strategy import optimize_donchian
from ohlc_permutation_tools import get_permutation


# -----------------------------
# Load and select the in-sample period
# -----------------------------
price_data = pd.read_parquet("BTCUSD3600.pq")
price_data.index = price_data.index.astype("datetime64[s]")

in_sample_data = price_data[(price_data.index.year >= 2016) & (price_data.index.year < 2020)]


# -----------------------------
# Compute the real in-sample best Profit Factor
# -----------------------------
best_real_lookback, best_real_profit_factor = optimize_donchian(in_sample_data)
print("In-sample PF", best_real_profit_factor, "Best Lookback", best_real_lookback)


# -----------------------------
# Monte Carlo Permutation Test (MCPT)
# -----------------------------
# Goal:
#   Compare the real best PF to the distribution of best PF values obtained from
#   "similar-looking but shuffled" versions of the price series.
number_of_permutations = 1000

# Start at 1 so the p-value can never be exactly 0.
count_permutations_beating_real = 1
permutation_profit_factors = []

print("In-Sample MCPT")
for permutation_id in tqdm(range(1, number_of_permutations)):
    permuted_series = get_permutation(in_sample_data)

    _, best_permuted_profit_factor = optimize_donchian(permuted_series)

    if best_permuted_profit_factor >= best_real_profit_factor:
        count_permutations_beating_real += 1

    permutation_profit_factors.append(best_permuted_profit_factor)

insample_mcpt_pval = count_permutations_beating_real / number_of_permutations
print(f"In-sample MCPT P-Value: {insample_mcpt_pval}")


# -----------------------------
# Plot the permutation distribution
# -----------------------------
plt.style.use("dark_background")
pd.Series(permutation_profit_factors).hist(label="Permutations")
plt.axvline(best_real_profit_factor, label="Real")
plt.xlabel("Profit Factor")
plt.title(f"In-sample MCPT. P-Value: {insample_mcpt_pval}")
plt.grid(False)
plt.legend()
plt.show()
