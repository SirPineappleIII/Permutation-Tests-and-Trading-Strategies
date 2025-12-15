import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from decision_tree_strategy import train_tree, tree_strategy
from ohlc_permutation_tools import get_permutation


# -----------------------------
# Load and prepare data
# -----------------------------
price_data = pd.read_parquet("BTCUSD3600.pq")
price_data.index = price_data.index.astype("datetime64[s]")

# Next-bar return used when evaluating the strategy
price_data["r"] = np.log(price_data["close"]).diff().shift(-1)

in_sample_data = price_data[(price_data.index.year >= 2016) & (price_data.index.year < 2020)]


# -----------------------------
# Train and evaluate on real data (in-sample)
# -----------------------------
real_model = train_tree(in_sample_data)
real_signal, real_profit_factor = tree_strategy(in_sample_data, real_model)


# -----------------------------
# Monte Carlo Permutation Test (MCPT)
# -----------------------------
# We permute the in-sample OHLC series, retrain the model each time,
# and see how often the permuted PF >= the real PF.
number_of_permutations = 1000
count_permutations_beating_real = 1
permutation_profit_factors = []

print("In-Sample MCPT")
for permutation_id in tqdm(range(1, number_of_permutations)):
    permuted_data = get_permutation(in_sample_data)

    permuted_model = train_tree(permuted_data)
    _, permuted_profit_factor = tree_strategy(permuted_data, permuted_model)

    if permuted_profit_factor >= real_profit_factor:
        count_permutations_beating_real += 1

    permutation_profit_factors.append(permuted_profit_factor)

insample_mcpt_pval = count_permutations_beating_real / number_of_permutations
print(f"In-sample MCPT P-Value: {insample_mcpt_pval}")


# -----------------------------
# Plot results
# -----------------------------
plt.style.use("dark_background")
pd.Series(permutation_profit_factors).hist(label="Permutations")
plt.axvline(real_profit_factor, label="Real")
plt.xlabel("Profit Factor")
plt.title(f"In-sample MCPT. P-Value: {insample_mcpt_pval}")
plt.grid(False)
plt.legend()
plt.show()
