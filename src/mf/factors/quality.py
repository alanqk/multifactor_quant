"""Simplified QMJ: profitability, growth, safety."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mf.data.loader import asof_fundamental_panel
from mf.factors.utils import cs_rank, safe_div


def _cagr_from_level(level: pd.DataFrame, years: int, min_years: int) -> pd.DataFrame:
    """Approximate N-year CAGR of a quarterly/TTM fundamental level panel.

    Uses shift by ~252 * years trading days on the daily PIT panel.
    """
    # trading-day approximation
    lag = int(252 * years)
    min_lag = int(252 * min_years)
    past = level.shift(lag)
    # if 5y mostly empty (short sample), try min_years
    ratio = level / past.replace(0, np.nan)
    cagr = ratio.pow(1.0 / years) - 1.0
    # fallback shorter window where 5y unavailable
    past_min = level.shift(min_lag)
    ratio_min = level / past_min.replace(0, np.nan)
    cagr_min = ratio_min.pow(1.0 / min_years) - 1.0
    return cagr.fillna(cagr_min)


def _growth_on_calendar(
    fund: pd.DataFrame,
    quarters: int = 20,
    min_years: float = 4.5,
    fallback_quarters: int = 12,
    fallback_min_years: float = 2.5,
) -> pd.Series:
    """CAGR of GP/assets over ``quarters`` filings, timed by the actual date gap.

    Shifting a *daily* panel by 252 x years (see :func:`_cagr_from_level`) needs
    years of price history; the fundamentals frame already carries the filings,
    so the lag can be applied per company and annualised by the real elapsed
    years.  That also tolerates irregular reporting and short histories.
    """
    fund = fund.sort_values(["ticker", "date"], kind="mergesort")
    level = safe_div(fund["gp"], fund["assets"])

    def _lag(k: int, floor: float) -> pd.Series:
        g = fund.groupby("ticker", sort=False)
        lag_date = g["date"].shift(k)
        lag_level = level.groupby(fund["ticker"], sort=False).shift(k)
        years = (fund["date"] - lag_date).dt.days / 365.25
        years = years.where(years > 0)
        ratio = level / lag_level.where(lag_level > 0)
        return ratio.pow(1.0 / years).sub(1.0).where(years >= floor)

    return _lag(quarters, min_years).fillna(_lag(fallback_quarters, fallback_min_years))


def quality_factor_pit(
    fundamentals: pd.DataFrame,
    dates: pd.DatetimeIndex,
    tickers: pd.Index | list,
    *,
    dimension: str = "ART",
    quarters: int = 20,
    min_years: float = 4.5,
    zero_debt_coverage: float | None = 100.0,
    neutral_missing_safety: bool = True,
) -> pd.DataFrame:
    """Same three ranks as :func:`quality_factor`, built on calendar filings.

    Cheap to call on month-end dates (the as-of panel only spans those dates),
    and the growth dimension does not depend on how much *price* history was
    loaded, so a 2016 signal can still see the 2011 gross-profit level.

    Safety needs ``intexp`` (Compustat ``xintq``) in the fundamentals frame -- a
    cache built without it leaves every coverage NaN and the factor silently
    degrades to two dimensions.  ``neutral_missing_safety`` scores a name whose
    coverage is still unknown at the median instead of averaging it over two
    dimensions, which would otherwise hand it an unearned advantage.
    """
    tickers = pd.Index(tickers)
    dates = pd.DatetimeIndex(dates)

    fund = fundamentals
    if "dimension" in fund.columns:
        fund = fund[fund["dimension"] == dimension]
    fund = fund[fund["ticker"].isin(tickers)].copy()
    if fund.empty:
        return pd.DataFrame(np.nan, index=dates, columns=tickers)

    fund["_gpa"] = safe_div(fund["gp"], fund["assets"])
    fund["_growth"] = _growth_on_calendar(fund, quarters=quarters, min_years=min_years)

    coverage = safe_div(fund["ebit"], fund["intexp"].abs())
    if zero_debt_coverage is not None:
        # A missing interest line only means "no burden" when the firm really
        # carries no debt.  Compustat leaves xintq blank for debt-free names,
        # but also for plenty of loss-makers; without the debt check those get
        # the top safety score and the sleeve fills up with unprofitable firms.
        no_interest = fund["intexp"].fillna(0.0).abs().le(1e-9)
        if "debt" in fund.columns:
            no_interest &= fund["debt"].fillna(0.0).le(1e-9)
        coverage = coverage.mask(no_interest & fund["ebit"].gt(0), zero_debt_coverage)
    if coverage.isna().all():
        coverage = -fund["leverage"]
    fund["_coverage"] = coverage.clip(lower=-10, upper=100)

    panel = asof_fundamental_panel(
        fund, dates, list(tickers), ["_gpa", "_growth", "_coverage"], dimension=dimension)
    rank_cov = cs_rank(panel["_coverage"], ascending=True)
    if neutral_missing_safety:
        rank_cov = rank_cov.fillna(0.5)
    ranks = [
        cs_rank(panel["_gpa"], ascending=True),
        cs_rank(panel["_growth"], ascending=True),
        rank_cov,
    ]
    stacked = pd.concat(ranks, axis=0, keys=range(len(ranks)))
    return stacked.groupby(level=1).mean()


def quality_factor(
    close: pd.DataFrame,
    fundamentals: pd.DataFrame,
    *,
    dimension: str = "ART",
    target_cagr_years: int = 5,
    min_years: int = 3,
    zero_debt_coverage: float | None = None,
) -> pd.DataFrame:
    """Mean of the profitability / growth / safety percentile ranks.

    ``zero_debt_coverage`` decides what a firm with *no interest expense* scores
    on safety.  Left at ``None`` (the long-standing default) the ratio is NaN and
    the name is averaged over the two remaining dimensions.  Passing a number
    (100 is the clip ceiling) credits debt-free firms with the maximum coverage.
    Safety is only ever measured when the fundamentals carry ``intexp``; without
    it the function falls through to low leverage.
    """
    tickers = list(close.columns)
    dates = pd.DatetimeIndex(close.index)
    fields = ["gp", "assets", "ebit", "intexp", "interestcoverage", "leverage"]
    panel = asof_fundamental_panel(fundamentals, dates, tickers, fields, dimension=dimension)

    gpa = safe_div(panel["gp"], panel["assets"])  # gross profits / assets
    growth = _cagr_from_level(gpa, years=target_cagr_years, min_years=min_years)

    # safety: interest coverage; compute it, else fall back to low leverage
    coverage = panel["interestcoverage"]
    if coverage.isna().all().all():
        coverage = safe_div(panel["ebit"], panel["intexp"].abs())
    if coverage.isna().all().all():
        coverage = -panel["leverage"]
    if zero_debt_coverage is not None:
        no_debt = panel["intexp"].fillna(0.0).abs().le(1e-9) & panel["ebit"].gt(0)
        coverage = coverage.mask(no_debt, zero_debt_coverage)
    # cap extremes
    coverage = coverage.clip(lower=-10, upper=100)

    ranks = [
        cs_rank(gpa, ascending=True),
        cs_rank(growth, ascending=True),
        cs_rank(coverage, ascending=True),
    ]
    stacked = pd.concat(ranks, axis=0, keys=range(len(ranks)))
    return stacked.groupby(level=1).mean()
