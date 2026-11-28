import matplotlib.pyplot as plt
import pandas as pd

from bayesian_portfolio.portfolio import calculate_buy_and_hold
from bayesian_portfolio.metrics import (
    calculate_daily_returns,
    calculate_total_return,
    calculate_drawdown,
    calculate_max_drawdown,
)


def main():
    # Date fictive pentru două active.
    prices = pd.DataFrame(
        {
            "Asset A": [100, 102, 98, 104, 103],
            "Asset B": [100, 99, 97, 100, 102],
        },
        index=pd.date_range("2026-01-05", periods=5, freq="B"),
    )
    prices.index.name = "Date"

    initial_capital = 10_000

    initial_weights = pd.Series(
        {
            "Asset A": 0.5,
            "Asset B": 0.5,
        }
    )

    # Cumpărăm în prima zi și păstrăm deținerile.
    # Exemplul nu include rebalansare sau costuri.
    portfolio_value = calculate_buy_and_hold(
        prices=prices,
        initial_weights=initial_weights,
        initial_capital=initial_capital,
    )

    # Metricile sunt calculate ca fracții.
    daily_returns = calculate_daily_returns(portfolio_value)
    total_return = calculate_total_return(portfolio_value)
    drawdown = calculate_drawdown(portfolio_value)
    max_drawdown = calculate_max_drawdown(portfolio_value)

    # Conversia în procente se face doar pentru afișare.
    results = pd.DataFrame(
        {
            "Portfolio value": portfolio_value,
            "Daily return (%)": daily_returns * 100,
            "Drawdown (%)": drawdown * 100,
        }
    )

    print("Daily portfolio results:")
    print(results.round(2).to_string())

    print("\nPortfolio summary:")
    print(f"Initial capital: {initial_capital:.2f}")
    print(f"Final capital: {portfolio_value.iloc[-1]:.2f}")
    print(f"Total return: {total_return:.2%}")
    print(f"Maximum drawdown: {max_drawdown:.2%}")

    fig, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(10, 7),
        sharex=True,
    )

    portfolio_value.plot(
        ax=axes[0],
        title="Synthetic buy-and-hold portfolio",
        ylabel="Portfolio value",
        marker="o",
    )
    axes[0].grid(True, alpha=0.3)

    (drawdown * 100).plot(
        ax=axes[1],
        title="Drawdown",
        ylabel="Drawdown (%)",
        xlabel="Date",
        marker="o",
    )
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()