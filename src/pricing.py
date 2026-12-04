"""Daily exercise and hedge targets for a close-monitored knock-out put."""

from math import ceil, exp, nextafter, sqrt


GRID_STEP = 0.25
SESSIONS_PER_YEAR = 252
PROBABILITIES = (1 / 6, 2 / 3, 1 / 6)


class PutModel:
    def __init__(self, contract, sessions, volatility, distribution_yield, rate):
        self.contract = contract
        growth = exp(rate / SESSIONS_PER_YEAR)
        self.discount = 1 / growth
        # A fraction of each next close is distributed, so price + cash earns r on average.
        self.with_distribution = exp(distribution_yield / SESSIONS_PER_YEAR)
        spread = volatility * sqrt(3 / SESSIONS_PER_YEAR)
        if spread < 0 or spread >= growth:
            raise ValueError("Volatility must give positive daily fund prices")
        self.price_factors = tuple(
            (growth + shock) / self.with_distribution for shock in (-spread, 0, spread)
        )

        # The last node is still alive. At or above the barrier the value jumps to zero.
        self.grid = [i * GRID_STEP for i in range(ceil(contract.barrier / GRID_STEP))]
        self.grid.append(nextafter(contract.barrier, 0.0))
        self.continuation = [[0.0] * len(self.grid)]  # At expiry only intrinsic value remains.
        for remaining in range(1, sessions + 1):
            row = [
                self.discount * sum(
                    p * self.value(remaining - 1, level * factor)
                    for p, factor in zip(PROBABILITIES, self.price_factors)
                )
                for level in self.grid
            ]
            self.continuation.append(row)

    def continuation_value(self, remaining, level):
        """Linear interpolation between two live grid points."""
        i = min(int(level / GRID_STEP), len(self.grid) - 2)
        weight = (level - self.grid[i]) / (self.grid[i + 1] - self.grid[i])
        row = self.continuation[remaining]
        return row[i] + weight * (row[i + 1] - row[i])

    def value(self, remaining, level):
        if level >= self.contract.barrier:
            return 0.0
        return max(self.contract.strike - level, self.continuation_value(remaining, level))

    def exercise(self, state):
        return self.exercise_at(state.sessions_left, state.levels[-1])

    def exercise_at(self, remaining, level):
        payoff = self.contract.strike - level
        return payoff > 0 and payoff >= self.continuation_value(remaining, level)

    def delta(self, remaining, level):
        low = max(0.0, level - GRID_STEP)
        high = min(self.grid[-1], level + GRID_STEP)
        return (self.value(remaining, high) - self.value(remaining, low)) / (high - low)

    def minimum_variance(self, remaining, level):
        low = level * self.price_factors[0]
        high = level * self.price_factors[2]
        if low == high:
            return 0.0
        # The middle gain equals its mean and both tails have the same probability.
        # Cov(liability, gain) / Var(gain) therefore reduces to this two-tail slope.
        liability_change = self.value(remaining - 1, high) - self.value(remaining - 1, low)
        gain_change = (high - low) * self.with_distribution
        return liability_change / gain_change
