import pandas as pd


def calculate_buy_and_hold(
    prices: pd.DataFrame,
    initial_weights: pd.Series,
    initial_capital: float,
) -> pd.Series:
    """Calculate portfolio value with fixed holdings and no trading costs."""
    units = initial_capital * initial_weights / prices.iloc[0]
    portfolio_value = prices.mul(units, axis="columns").sum(axis=1)

    return portfolio_value.rename("portfolio_value")