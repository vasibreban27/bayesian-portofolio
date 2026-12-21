import pandas as pd
import pytest

from bayesian_portfolio.portfolio import calculate_buy_and_hold


@pytest.mark.parametrize(
    "weights",
    [
        {"A": 1.0},
        {"A": 0.5, "B": 0.5, "C": 0.0},
        {"A": 0.5, "C": 0.5},
    ],
)
def test_buy_and_hold_rejects_mismatched_labels(weights):
    prices = pd.DataFrame({"A": [100], "B": [50]})

    with pytest.raises(ValueError, match="Weight labels must match the price columns"):
        calculate_buy_and_hold(prices, pd.Series(weights), 1000)


@pytest.mark.parametrize(
    ("price_columns", "weight_labels"),
    [
        (["A", "B", "B"], ["A", "A", "B"]),
        (["A", "B", "B"], ["A", "B", "C"]),
        (["A", "B", "C"], ["A", "A", "B"]),
    ],
    ids=["both", "prices-only", "weights-only"],
)
def test_buy_and_hold_rejects_duplicate_labels(price_columns, weight_labels):
    prices = pd.DataFrame([[100, 50, 60]], columns=price_columns)
    weights = pd.Series([0.5, 0.25, 0.25], index=weight_labels)

    with pytest.raises(ValueError, match="Weight labels must match the price columns"):
        calculate_buy_and_hold(prices, weights, 1000)


@pytest.mark.parametrize("weight", [0.3 - 2e-9, 0.3 + 2e-9, float("nan")])
def test_buy_and_hold_rejects_invalid_weight_sum(weight):
    prices = pd.DataFrame({"A": [100], "B": [50]})
    weights = pd.Series({"A": 0.7, "B": weight})

    with pytest.raises(ValueError, match="Weights must sum to 1"):
        calculate_buy_and_hold(prices, weights, 1000)


@pytest.mark.parametrize("weight", [0.3, 0.3 + 5e-10])
def test_buy_and_hold_accepts_reordered_weights_within_tolerance(weight):
    prices = pd.DataFrame({"A": [100, 110], "B": [50, 40]})
    weights = pd.Series({"B": weight, "A": 0.7})

    result = calculate_buy_and_hold(prices, weights, 1000)

    expected = pd.Series(
        [700 + 1000 * weight, 770 + 800 * weight], name="portfolio_value"
    )
    pd.testing.assert_series_equal(result, expected, rtol=0, atol=1e-10)
