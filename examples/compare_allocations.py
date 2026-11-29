import matplotlib.pyplot as plt
import pandas as pd

from bayesian_portfolio.portfolio import calculate_buy_and_hold
from bayesian_portfolio.metrics import (
    calculate_total_return,
    calculate_drawdown,
    calculate_max_drawdown,
)


def main():
    prices = pd.DataFrame(
        {
            "Asset A": [100, 102, 98, 104, 103],
            "Asset B": [100, 99, 97, 100, 102],
        },
        index=pd.date_range("2026-01-05", periods=5, freq="B"),
    )
    prices.index.name = "Date"

    initial_capital = 10_000

    allocations = {
        "A 50% / B 50%": pd.Series(
            {"Asset A": 0.5, "Asset B": 0.5}
        ),
        "A 80% / B 20%": pd.Series(
            {"Asset A": 0.8, "Asset B": 0.2}
        ),
        "A 20% / B 80%": pd.Series(
            {"Asset A": 0.2, "Asset B": 0.8}
        ),
    }

    portfolio_values = {}
    portfolio_drawdowns = {}
    summary_rows = []

    for name, weights in allocations.items():
        values = calculate_buy_and_hold(
            prices=prices,
            initial_weights=weights,
            initial_capital=initial_capital,
        )

        portfolio_values[name] = values
        portfolio_drawdowns[name] = calculate_drawdown(values)

        summary_rows.append(
            {
                "Allocation": name,
                "Final capital": values.iloc[-1],
                "Total return (%)": calculate_total_return(values) * 100,
                "Max drawdown (%)": calculate_max_drawdown(values) * 100,
            }
        )

    summary = pd.DataFrame(summary_rows).set_index("Allocation")
    print(summary.round(2).to_string())

    values_df = pd.DataFrame(portfolio_values)
    drawdowns_df = pd.DataFrame(portfolio_drawdowns)

    fig, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(11, 8),
        sharex=True,
    )

    values_df.plot(
        ax=axes[0],
        title="Comparison of initial allocations",
        ylabel="Portfolio value",
        marker="o",
    )

    (drawdowns_df * 100).plot(
        ax=axes[1],
        title="Drawdown comparison",
        ylabel="Drawdown (%)",
        xlabel="Date",
        marker="o",
    )

    for ax in axes:
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()