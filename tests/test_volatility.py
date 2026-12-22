from math import sqrt

import pandas as pd
import pytest

from bayesian_portfolio.metrics import calculate_annualized_volatility


def test_annualized_volatility_default_periods():
    values = pd.Series([100, 120, 96])

    # Returns of 0.20 and -0.20 give sample variance 0.08.
    assert calculate_annualized_volatility(values) == pytest.approx(sqrt(20.16))


def test_annualized_volatility_custom_periods():
    values = pd.Series([100, 120, 120, 96])

    # Returns of 0.20, 0, and -0.20 give sample variance 0.04.
    assert calculate_annualized_volatility(
        values, periods_per_year=25
    ) == pytest.approx(1.0)
