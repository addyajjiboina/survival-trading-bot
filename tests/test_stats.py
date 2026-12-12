import math

import pytest

from survival.stats import daily_returns, max_drawdown, sharpe, volatility


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([100.0, 110.0, 99.0], [0.1, -0.1]),
        ([100.0], []),
        ([0.0, 5.0, 10.0], [1.0]),  # a step starting at zero is skipped
    ],
)
def test_daily_returns(values: list[float], expected: list[float]) -> None:
    assert daily_returns(values) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("values", "start", "expected"),
    [
        ([100.0, 120.0, 90.0, 130.0], None, 0.25),
        ([100.0, 101.0, 102.0], None, 0.0),
        ([90.0, 95.0], 100.0, 0.10),  # starting capital counts as the first peak
        ([], None, 0.0),
    ],
)
def test_max_drawdown(
    values: list[float], start: float | None, expected: float
) -> None:
    assert max_drawdown(values, start=start) == pytest.approx(expected)


@pytest.mark.parametrize("returns", [[], [0.01], [0.01, 0.01, 0.01]])
def test_sharpe_needs_varying_returns(returns: list[float]) -> None:
    assert sharpe(returns) is None


def test_sharpe_and_volatility_annualise_over_365_days() -> None:
    returns = [0.01, -0.005, 0.02, 0.0]
    mean = sum(returns) / 4
    sd = math.sqrt(sum((r - mean) ** 2 for r in returns) / 3)
    assert sharpe(returns) == pytest.approx(mean / sd * math.sqrt(365))
    assert volatility(returns) == pytest.approx(sd * math.sqrt(365))
    assert sharpe([-r for r in returns]) == pytest.approx(-(mean / sd) * math.sqrt(365))


def test_payoff_matches_the_flash_9_example() -> None:
    from survival.stats import payoff

    p = payoff([37.0] * 148 + [-105.0] * 14)
    assert p.payoff_ratio == pytest.approx(37 / 105)
    assert p.breakeven_win_rate == pytest.approx(105 / 142)
    assert p.win_rate == pytest.approx(148 / 162)
    assert p.expectancy == pytest.approx((148 * 37 - 14 * 105) / 162)


@pytest.mark.parametrize("pnls", [[], [5.0, 3.0], [-2.0]])
def test_payoff_handles_no_wins_or_no_losses(pnls: list[float]) -> None:
    from survival.stats import payoff

    p = payoff(pnls)
    assert p.breakeven_win_rate is None
