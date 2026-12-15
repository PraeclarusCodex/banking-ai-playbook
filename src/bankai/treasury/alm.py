"""Interest-rate risk in the banking book (IRRBB): repricing gap, NII and EVE sensitivity.

A bank funds long fixed-rate loans with short deposits. When rates rise, deposits reprice
first and net interest income (NII) falls; the present value of the long assets falls more
than that of the short liabilities, so the economic value of equity (EVE) falls. Basel's
IRRBB standard asks for both views under prescribed shocks (e.g. +/-200bp parallel).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BUCKETS = [(0, 0.25), (0.25, 1), (1, 3), (3, 5), (5, 10), (10, 30)]


@dataclass(frozen=True)
class CashFlow:
    amount: float  # positive for assets, negative for liabilities
    years: float  # time to repricing (floating) or to cash flow (fixed)
    rate: float  # contractual rate


def repricing_gap(flows: list[CashFlow]) -> list[tuple[str, float]]:
    """Assets minus liabilities repricing inside each time bucket."""
    out = []
    for lo, hi in BUCKETS:
        gap = sum(f.amount for f in flows if lo <= f.years < hi)
        out.append((f"{lo}-{hi}y", gap))
    return out


def nii_sensitivity(flows: list[CashFlow], shock: float, horizon: float = 1.0) -> float:
    """Change in 12-month NII if rates move by ``shock`` (e.g. 0.02) and stay there.

    Each position that reprices inside the horizon earns or pays the shock for the rest of it.
    """
    return float(sum(f.amount * shock * (horizon - f.years) for f in flows if f.years < horizon))


def pv(flows: list[CashFlow], curve: float) -> float:
    return float(sum(f.amount * np.exp(-curve * f.years) for f in flows))


def eve_sensitivity(flows: list[CashFlow], shock: float, base_curve: float = 0.03) -> float:
    """Change in economic value of equity under a parallel shift of a flat curve."""
    return pv(flows, base_curve + shock) - pv(flows, base_curve)


def example_balance_sheet() -> list[CashFlow]:
    return [
        CashFlow(400, 0.1, 0.04),  # floating corporate loans
        CashFlow(300, 7.0, 0.05),  # fixed mortgages
        CashFlow(200, 3.0, 0.045),  # fixed consumer/auto loans
        CashFlow(150, 4.0, 0.035),  # government bonds
        CashFlow(-600, 0.1, 0.02),  # demand and short term deposits
        CashFlow(-250, 0.8, 0.03),  # time deposits
        CashFlow(-200, 2.0, 0.035),  # wholesale funding / bonds issued
    ]
