import pandas as pd
import pytest

from bayesian_portfolio.portfolio import calculate_buy_and_hold


def test_buy_and_hold_with_unequal_weights():
    prices = pd.DataFrame({"A": [100, 110, 90], "B": [50, 40, 60]})
    initial_weights = pd.Series({"A": 0.7, "B": 0.3})
    initial_capital = 1000

    portfolio_value = calculate_buy_and_hold(prices, initial_weights, initial_capital)

    # The initial allocations buy seven units of A and six units of B.
    assert portfolio_value.tolist() == pytest.approx([1000, 1010, 990])
    assert portfolio_value.name == "portfolio_value"
    assert portfolio_value.iloc[0] == initial_capital
