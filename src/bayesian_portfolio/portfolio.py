from math import isclose

import pandas as pd


def calculate_buy_and_hold(
    prices: pd.DataFrame,
    initial_weights: pd.Series,
    initial_capital: float,
) -> pd.Series:
    """Calculate portfolio value with fixed holdings and no trading costs."""
    _validate_weights(prices, initial_weights)

    units = initial_capital * initial_weights / prices.iloc[0]
    portfolio_value = prices.mul(units, axis="columns").sum(axis=1)

    return portfolio_value.rename("portfolio_value")


def _validate_weights(prices: pd.DataFrame, initial_weights: pd.Series) -> None:
    weight_labels = initial_weights.index
    price_columns = prices.columns
    if (
        len(weight_labels) != len(price_columns)
        or weight_labels.has_duplicates
        or price_columns.has_duplicates
        or not weight_labels.difference(price_columns).empty
        or not price_columns.difference(weight_labels).empty
    ):
        raise ValueError("Weight labels must match the price columns.")

    weight_sum = initial_weights.sum(skipna=False)
    if pd.isna(weight_sum) or not isclose(weight_sum, 1, rel_tol=0, abs_tol=1e-9):
        raise ValueError("Weights must sum to 1.")
