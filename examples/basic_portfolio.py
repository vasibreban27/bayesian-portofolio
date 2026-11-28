import matplotlib.pyplot as plt
import pandas as pd


def main():
    prices = pd.DataFrame(
        {
            "Asset A": [100, 102, 98, 104, 103],
            "Asset B": [100, 99, 97, 100, 102],
        },
        index=pd.date_range("2026-01-05", periods=5, freq="B"),
    )

    initial_capital = 10_000
    initial_weights = pd.Series(
        {"Asset A": 0.2, "Asset B": 0.8}
    )

    # Cumpărăm în prima zi și păstrăm deținerile.
    units = initial_capital * initial_weights / prices.iloc[0]

    portfolio_value = prices.mul(units).sum(axis=1)
    daily_returns = portfolio_value.pct_change(fill_method=None)

    running_peak = portfolio_value.cummax()
    drawdown = portfolio_value / running_peak - 1

    total_return = portfolio_value.iloc[-1] / initial_capital - 1
    max_drawdown = drawdown.min()

    results = pd.DataFrame(
        {
            "Portfolio value": portfolio_value,
            "Daily return (%)": daily_returns * 100,
            "Drawdown (%)": drawdown * 100,
        }
    )

    print(results.round(2))
    print(f"\nFinal capital: {portfolio_value.iloc[-1]:.2f}")
    print(f"Total return: {total_return:.2%}")
    print(f"Maximum drawdown: {max_drawdown:.2%}")

    total_return = portfolio_value.iloc[-1] / initial_capital - 1

    print(portfolio_value)
    print(f"\nFinal capital: {portfolio_value.iloc[-1]:.2f}")
    print(f"Total return: {total_return:.2%}")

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

    (drawdown * 100).plot(
        ax=axes[1],
        title="Drawdown",
        ylabel="Drawdown (%)",
        xlabel="Date",
        marker="o",
    )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()