"""IFRS 9 expected credit loss: ECL = PD x LGD x EAD, with 12-month or lifetime horizon by stage.

Stage 1: performing                    -> 12-month ECL
Stage 2: significant increase in risk  -> lifetime ECL
Stage 3: credit-impaired (90+ dpd)     -> lifetime ECL with PD = 1
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Exposure:
    ead: float  # exposure at default
    lgd: float  # loss given default, 0..1
    pd_12m: float  # current 12-month PD
    pd_12m_at_origination: float
    remaining_years: float
    days_past_due: int = 0


def stage(e: Exposure, sicr_multiple: float = 2.0) -> int:
    """Stage by days past due and a relative-PD significant-increase-in-credit-risk test."""
    if e.days_past_due >= 90:
        return 3
    if e.days_past_due >= 30 or e.pd_12m >= sicr_multiple * e.pd_12m_at_origination:
        return 2
    return 1


def lifetime_pd(pd_12m: float, years: float) -> float:
    """Constant-hazard extrapolation of a 12-month PD; real models use PD term structures."""
    return 1 - (1 - pd_12m) ** max(years, 1.0)


def expected_credit_loss(e: Exposure) -> float:
    s = stage(e)
    if s == 3:
        pd = 1.0
    elif s == 2:
        pd = lifetime_pd(e.pd_12m, e.remaining_years)
    else:
        pd = e.pd_12m
    return pd * e.lgd * e.ead
