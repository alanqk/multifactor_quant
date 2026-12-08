"""Rule parameters and the input column contract.

Every number here comes from the V2 specification (2026-12-03); do not retune
them to chase a target return.  The column names below are the contract between
:mod:`ashare.data` and whoever prepares the parquet files.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# ---------------------------------------------------------------- universe --
MIN_SIZE_GROUP_PCT = 0.01     # k_min: 1% of N, half-up rounding
SMALL_CAP_HALF = 0.5          # k_half: the small-cap pool stops at the median
BOARDS = ("main", "gem", "star", "bse")
BSE_START = "2021-11-15"      # BSE listings before this date are not investable

# ----------------------------------------------------------------- factors --
L_VOL_WINDOW = 252            # low-vol window (trading days)
L_VOL_MIN_VALID = 202         # at least this many valid daily returns
L_VOL_RECENT_DAYS = 5         # ... and at least L_VOL_RECENT_MIN inside the last N
L_VOL_RECENT_MIN = 1

RESID_WINDOW = 36             # OLS months, including the signal month
RESID_MIN_MONTHS = 24         # at least this many usable regression months
RESID_AVG_MONTHS = 6          # average the last 6 months of residuals
RESID_MIN_AVG = 4             # at least this many usable residual months
IND_MIN_NAMES_REG = 6         # industry regression needs >= 6 names incl. self
IND_MIN_NAMES_SCORE = 5       # industry size score needs >= 5 names

IC_MONTHS = 12                # 12 trailing finished holding months
IC_MIN_NAMES = 30             # a month needs >= 30 candidates to form an IC

# Fixed fallback weights when any of the 12 x 5 IC cells is missing.
FALLBACK_WEIGHTS = {
    "dividend": 0.2375,
    "value": 0.2375,
    "quality_growth": 0.2375,
    "low_vol": 0.2375,
    "residual_momentum": 0.05,
}

INDUSTRY_SIZE_WEIGHT = 1.0 / 6.0     # fixed share of the composite score
FIVE_FACTORS_WEIGHT = 5.0 / 6.0
N_STOCKS = 20

# ------------------------------------------------------------------- engine --
COST_ONE_WAY = 0.001          # 0.1% per side, the only trading cost
PRICE_LIMIT_EPS = 0.0049      # a close within this of the limit blocks the side
BUY_GUARD = 0.10              # skip a buy when today's total-return factor > 1.10
CONSECUTIVE_LIMIT_PCTS = (0.05, 0.10, 0.20, 0.30)   # fallback limit inference
HALT_DAYS = ("2016-01-04", "2016-01-07")            # circuit-breaker sessions

TARGET_VOL = 0.15             # 15% target volatility for the live account
EXPOSURE_MIN = 0.20
EXPOSURE_MAX = 1.00
EXPOSURE_STEP = 0.10          # rounded to the nearest 10% step
VOL_WINDOW = 60               # trading days of full-account returns
TRADING_DAYS_PER_YEAR = 252

# ------------------------------------------------------------------- inputs --
#: column contract, one dict per input file
COLUMNS = {
    "calendar": ["date"],
    "daily": ["date", "code", "close", "preclose", "adj_factor", "volume",
              "limit_up", "limit_down", "status"],
    "market_cap": ["date", "code", "total_mv"],
    "securities": ["code", "list_date", "delist_date", "board", "is_b_share", "is_cdr"],
    "code_changes": ["old_code", "new_code", "effective_date"],
    "industry": ["code", "sw_l1", "in_date", "out_date"],
    "financials": ["code", "report_period", "announce_date", "version",
                   "ni", "extra_item", "revenue", "total_revenue", "cost",
                   "ocf", "asset", "equity"],
    "dividends": ["code", "ex_date", "announce_date", "cash_total"],
}

#: financial line items, in the specification's notation
FLOW_ITEMS = ("ni", "extra_item", "revenue", "total_revenue", "cost", "ocf")
STOCK_ITEMS = ("asset", "equity")
FIN_ITEMS = FLOW_ITEMS + STOCK_ITEMS


@dataclass(frozen=True)
class StrategyParams:
    """Everything a run needs to be reproducible."""

    start: str = "2014-01-02"
    signal_start: str = "2013-12-31"
    warmup_start: str = "2002-01-01"
    vol_read_start: str = "2005-01-01"
    last_date: str | None = None
    min_size_group_pct: float = MIN_SIZE_GROUP_PCT
    small_cap_half: float = SMALL_CAP_HALF
    n_stocks: int = N_STOCKS
    cost_one_way: float = COST_ONE_WAY
    target_vol: float = TARGET_VOL
    exposure_min: float = EXPOSURE_MIN
    exposure_max: float = EXPOSURE_MAX
    exposure_step: float = EXPOSURE_STEP
    vol_window: int = VOL_WINDOW
    fallback_weights: dict[str, float] = field(default_factory=lambda: dict(FALLBACK_WEIGHTS))

    def k_min(self, n: int) -> int:
        """``floor((N + 50) / 100)``: 1% of ``n`` with half-up rounding."""
        return int(n * self.min_size_group_pct + 0.5)

    def k_half(self, n: int) -> int:
        """``floor(N / 2)``: the small-cap pool stops at the median rank."""
        return int(n * self.small_cap_half)


PARAMS = StrategyParams()
