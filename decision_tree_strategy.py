import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier


def train_tree(ohlc: pd.DataFrame):
    """
    Train a Decision Tree classifier to predict whether the next 24 hours
    are up or down (based on log price change).

    Features (model inputs):
      - log(close) change over the last 6 hours
      - log(close) change over the last 24 hours
      - log(close) change over the last 168 hours (1 week)

    Target (what the model tries to predict):
      - Sign of log(close) change over the NEXT 24 hours
        * up  -> 1
        * down -> -1
      - Then mapped to:
        * up  -> 1
        * down -> 0
        because the classifier expects labels like 0/1.
    """
    log_close_prices = np.log(ohlc["close"])

    # Build features (recent momentum at multiple time scales).
    log_change_6h = log_close_prices.diff(6)
    log_change_24h = log_close_prices.diff(24)
    log_change_1w = log_close_prices.diff(168)

    # Build target (future direction). shift(-24) aligns future outcome with current row.
    future_direction_sign = np.sign(log_close_prices.diff(24).shift(-24))

    # Convert -1/+1 into 0/1.
    future_direction_class = (future_direction_sign + 1) / 2

    # Combine everything to drop NaNs consistently.
    training_table = pd.concat(
        [log_change_6h, log_change_24h, log_change_1w, future_direction_class],
        axis=1,
    )
    training_table.columns = ["diff6", "diff24", "diff168", "target"]

    usable_rows = training_table.dropna()

    # X = features, y = labels
    feature_matrix = usable_rows[["diff6", "diff24", "diff168"]].to_numpy()
    label_vector = usable_rows["target"].astype(int).to_numpy()

    # Decision tree settings:
    # - min_samples_leaf reduces overfitting by preventing tiny leaf nodes.
    # - random_state makes results reproducible.
    model = DecisionTreeClassifier(min_samples_leaf=5, random_state=69)
    model.fit(feature_matrix, label_vector)

    return model


def tree_strategy(ohlc: pd.DataFrame, model):
    """
    Use a trained Decision Tree model to create a tradable signal and compute Profit Factor.

    Steps:
      1) Rebuild the same features used during training.
      2) Predict class 0/1 for each row where features exist.
      3) Align predictions back to the full OHLC index.
      4) Convert prediction to a trading position:
           predicted 1 -> long (+1)
           predicted 0 -> short (-1)
      5) Compute next-bar log returns and Profit Factor.
    """
    log_close_prices = np.log(ohlc["close"])

    # Rebuild the same features used in training.
    log_change_6h = log_close_prices.diff(6)
    log_change_24h = log_close_prices.diff(24)
    log_change_1w = log_close_prices.diff(168)

    feature_table = pd.concat([log_change_6h, log_change_24h, log_change_1w], axis=1)
    feature_table.columns = ["diff6", "diff24", "diff168"]

    usable_features = feature_table.dropna()

    # Predict 0/1 only where we have complete features.
    predicted_classes = model.predict(usable_features.to_numpy())
    predicted_classes = pd.Series(predicted_classes, index=usable_features.index)

    # Reindex back to the full timeline (NaN where we couldn’t predict).
    predicted_classes = predicted_classes.reindex(ohlc.index)

    # Convert predicted class into a tradable position (+1 long, -1 short).
    tradable_signal = np.where(predicted_classes > 0, 1, -1)
    tradable_signal = pd.Series(tradable_signal, index=ohlc.index)

    # Next-bar log return so signal at time t applies to return t -> t+1.
    next_bar_log_return = log_close_prices.diff().shift(-1)

    strategy_returns = tradable_signal * next_bar_log_return

    profit_factor = (
        strategy_returns[strategy_returns > 0].sum()
        / strategy_returns[strategy_returns < 0].abs().sum()
    )

    return tradable_signal, profit_factor


if __name__ == "__main__":
    df = pd.read_parquet("BTCUSD3600.pq")
    df.index = df.index.astype("datetime64[s]")

    # Next-bar return (close to close)
    df["r"] = np.log(df["close"]).diff().shift(-1)

    train_df = df[(df.index.year >= 2016) & (df.index.year < 2020)]

    trained_model = train_tree(train_df)
    in_sample_signal, in_sample_pf = tree_strategy(train_df, trained_model)
    print("In-sample PF:", in_sample_pf)

    (train_df["r"] * in_sample_signal).cumsum().plot()
    plt.title("Decision Tree Strategy (in-sample cumulative log return)")
    plt.show()
