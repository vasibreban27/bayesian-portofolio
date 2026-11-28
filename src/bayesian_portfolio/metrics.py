import pandas as pd


def calculate_daily_returns(values: pd.Series) -> pd.Series:
    """Calculate relative changes between consecutive observations."""
    return values.pct_change(fill_method=None)


def calculate_total_return(values: pd.Series) -> float:
    """Calculate total return over the observed period."""
    return float(values.iloc[-1] / values.iloc[0] - 1)


def calculate_drawdown(values: pd.Series) -> pd.Series:
    """Calculate declines from the highest value reached so far."""
    return values / values.cummax() - 1


def calculate_max_drawdown(values: pd.Series) -> float:
    """Return the largest drawdown as a non-positive fraction."""
    return float(calculate_drawdown(values).min())