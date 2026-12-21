import pandas as pd
import pytest

from bayesian_portfolio.metrics import (
    calculate_daily_returns,
    calculate_drawdown,
    calculate_max_drawdown,
    calculate_total_return,
)


def test_daily_and_total_returns():
    values = pd.Series([100, 120, 90])

    daily_returns = calculate_daily_returns(values)

    assert pd.isna(daily_returns.iloc[0])
    assert daily_returns.iloc[1:].tolist() == pytest.approx([0.20, -0.25])
    assert calculate_total_return(values) == pytest.approx(-0.10)


def test_drawdown_and_max_drawdown():
    values = pd.Series([100, 120, 90, 110, 130])

    assert calculate_drawdown(values).tolist() == pytest.approx(
        [0, 0, -0.25, -1 / 12, 0]
    )
    assert calculate_max_drawdown(values) == pytest.approx(-0.25)


def test_metrics_for_constant_values():
    values = pd.Series([100, 100, 100])

    daily_returns = calculate_daily_returns(values)

    assert pd.isna(daily_returns.iloc[0])
    assert daily_returns.iloc[1:].tolist() == [0, 0]
    assert calculate_total_return(values) == 0.0
    assert calculate_drawdown(values).tolist() == [0, 0, 0]
    assert calculate_max_drawdown(values) == 0.0
