import matplotlib.pyplot as plt
import pandas as pd


def main():
    prices = pd.DataFrame(
        {
            "Asset A": [100, 102, 101, 104, 103],
            "Asset B": [100, 99, 101, 100, 102],
        },
        index=pd.date_range("2026-01-05", periods=5, freq="B"),
    )

    initial_capital = 10_000
    initial_weights = pd.Series(
        {"Asset A": 0.5, "Asset B": 0.5}
    )

    # Cumpărăm în prima zi și păstrăm deținerile.
    units = initial_capital * initial_weights / prices.iloc[0]

    portfolio_value = prices.mul(units).sum(axis=1)
    total_return = portfolio_value.iloc[-1] / initial_capital - 1

    print(portfolio_value)
    print(f"\nFinal capital: {portfolio_value.iloc[-1]:.2f}")
    print(f"Total return: {total_return:.2%}")

    portfolio_value.plot(
        title="Synthetic portfolio — buy and hold",
        ylabel="Portfolio value",
        xlabel="Date",
        marker="o",
    )
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()