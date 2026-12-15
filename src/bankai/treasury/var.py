"""Value at Risk, Expected Shortfall and the Kupiec proportion-of-failures backtest.

Conventions: ``returns`` are daily P&L returns (losses negative); VaR and ES are reported as
positive loss numbers at confidence ``alpha`` (e.g. 0.99).
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def historical_var(returns: np.ndarray, alpha: float = 0.99) -> float:
    return float(-np.quantile(returns, 1 - alpha))


def parametric_var(returns: np.ndarray, alpha: float = 0.99) -> float:
    """Gaussian VaR. Understates tail risk when returns are fat-tailed — see the backtest."""
    mu, sigma = np.mean(returns), np.std(returns, ddof=1)
    return float(-(mu + sigma * stats.norm.ppf(1 - alpha)))


def expected_shortfall(returns: np.ndarray, alpha: float = 0.975) -> float:
    """Average loss beyond VaR. Basel FRTB uses ES at 97.5%."""
    var = historical_var(returns, alpha)
    tail = returns[returns <= -var]
    return float(-tail.mean())


def kupiec_pof(exceptions: int, n: int, alpha: float = 0.99) -> tuple[float, float]:
    """Likelihood-ratio test that the exception rate equals ``1 - alpha``. Returns (LR, p-value)."""
    p = 1 - alpha
    x = exceptions
    if x == 0:
        lr = -2 * n * np.log(1 - p)
    elif x == n:
        lr = -2 * n * np.log(p)
    else:
        phat = x / n
        lr = -2 * (
            (n - x) * np.log(1 - p) + x * np.log(p) - (n - x) * np.log(1 - phat) - x * np.log(phat)
        )
    return float(lr), float(1 - stats.chi2.cdf(lr, df=1))


def rolling_var_backtest(
    returns: np.ndarray, window: int = 250, alpha: float = 0.99, method: str = "historical"
) -> dict[str, float]:
    """One-day-ahead VaR from a trailing window; count days the loss exceeded it."""
    fn = historical_var if method == "historical" else parametric_var
    exc = 0
    n = 0
    for t in range(window, len(returns)):
        var = fn(returns[t - window : t], alpha)
        exc += int(returns[t] < -var)
        n += 1
    lr, pval = kupiec_pof(exc, n, alpha)
    return {"days": n, "exceptions": exc, "expected": n * (1 - alpha), "kupiec_p": pval}


def simulate_returns(
    n: int = 2000, dof: float = 3.5, vol: float = 0.01, seed: int = 0
) -> np.ndarray:
    """Fat-tailed (Student-t) daily returns scaled to ``vol``."""
    rng = np.random.default_rng(seed)
    t = rng.standard_t(dof, size=n)
    return t * vol / np.sqrt(dof / (dof - 2))
