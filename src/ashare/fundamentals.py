"""Point-in-time financial views: version choice, quarter anchor, SQ/TTM.

The rule uses two different version policies (spec 4.1):

* *earliest disclosed* — used by profit momentum, synchronous deterioration,
  quality and growth.  For every stock/report period take the earliest
  announcement date; if a field has several different non-null values on that
  date, or any of that date's records has it missing, the field is missing.
* *latest disclosed before the signal* — used by the composite value ratios
  (and restricted to report periods inside the last three years).  Same
  same-day rule, and a missing field is *not* backfilled from an older version.

Everything is cumulative (year-to-date) consolidated reporting.  When the input
carries ``freq``/``scope``/``stmt`` columns they are used to drop single-quarter
or parent-only records; otherwise every row is assumed to be one combined
cumulative version of the three statements.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ashare.schema import FIN_ITEMS

INCOME_ITEMS = ("ni", "extra_item", "revenue", "total_revenue", "cost")
BALANCE_ITEMS = ("asset", "equity")
REQUIRED_FIN_COLUMNS = ("code", "report_period", "announce_date", "version")

_STATEMENT_ALIASES = {
    "income": ("income", "is", "利润表"),
    "balance": ("balance", "bs", "资产负债表"),
    "cashflow": ("cashflow", "cf", "现金流量表"),
}
_CUMULATIVE_VALUES = ("cumulative", "cum", "ytd", "累计", "年初至今")
_CONSOLIDATED_VALUES = ("consolidated", "合并")


# --------------------------------------------------------------------- dates --
def quarter_index(ts) -> float:
    """Integer quarter index (``year * 4 + quarter - 1``) for a timestamp."""
    ts = pd.Timestamp(ts) if not isinstance(ts, pd.Timestamp) else ts
    if pd.isna(ts):
        return float("nan")
    return float(ts.year * 4 + (ts.month - 1) // 3)


def quarter_ends(qidx) -> np.ndarray:
    """Quarter-end timestamps for an array of quarter indices (NaT when NaN)."""
    q = np.asarray(qidx, dtype=float)
    out = np.full(q.shape, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    ok = np.isfinite(q)
    if ok.any():
        year = (q[ok] // 4).astype(int)
        month = (q[ok] % 4).astype(int) * 3 + 3
        starts = pd.to_datetime(pd.DataFrame({"year": year, "month": month, "day": 1}))
        out[ok] = (starts + pd.offsets.MonthEnd(0)).to_numpy()
    return out


def _valid_periods(period: pd.Series) -> pd.Series:
    """Keep natural quarter ends (3/6/9/12 month end), as spec 2.1 requires."""
    month_ok = period.dt.month.isin((3, 6, 9, 12))
    at_end = period.eq(period + pd.offsets.MonthEnd(0))
    return period.notna() & month_ok & at_end


# -------------------------------------------------------------------- arrays --
def _pdiv(num, den) -> np.ndarray:
    """Divide, requiring a finite positive denominator (spec 4.3)."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    out = np.full(num.shape, np.nan)
    ok = np.isfinite(num) & np.isfinite(den) & (den > 0)
    out[ok] = num[ok] / den[ok]
    return out


def _avg_positive(a, b) -> np.ndarray:
    """Average of two periods' balances; both must be finite and positive."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    out = np.full(a.shape, np.nan)
    ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    out[ok] = (a[ok] + b[ok]) / 2.0
    return out


class _Grid:
    """Dense ``(code, quarter)`` matrix per line item, read with NaN safety."""

    __slots__ = ("codes", "qmin", "nq", "arrays")

    def __init__(self, codes, qmin, nq, arrays):
        self.codes = codes
        self.qmin = qmin
        self.nq = nq
        self.arrays = arrays

    def take(self, field: str, rows: np.ndarray, qidx) -> np.ndarray:
        ci = np.asarray(qidx, dtype=float) - self.qmin
        ok = np.isfinite(ci)
        ci_int = np.where(ok, ci, 0).astype(int)
        ok &= (ci_int >= 0) & (ci_int < self.nq)
        out = np.full(rows.shape, np.nan)
        out[ok] = self.arrays[field][rows[ok], ci_int[ok]]
        return out


def _build_grid(frame: pd.DataFrame, fields, codes: np.ndarray,
                qmin: int, qmax: int) -> _Grid:
    qmin = int(qmin)
    nq = int(qmax) - qmin + 1
    arrays = {f: np.full((len(codes), nq), np.nan) for f in fields}
    pos = {c: i for i, c in enumerate(codes)}
    ri = np.fromiter((pos.get(c, -1) for c in frame["code"].to_numpy()),
                     dtype=int, count=len(frame))
    ci = frame["qidx"].to_numpy(dtype=float) - qmin
    ok = (ri >= 0) & np.isfinite(ci) & (ci >= 0) & (ci < nq)
    ri = ri[ok]
    ci = ci[ok].astype(int)
    for f in fields:
        arrays[f][ri, ci] = frame[f].to_numpy(dtype=float)[ok]
    return _Grid(codes, qmin, nq, arrays)


def _sq(grid: _Grid, field: str, rows: np.ndarray, q) -> np.ndarray:
    """Single-quarter flow: ``X(q)`` in Q1, else ``X(q) - X(q-1)``."""
    q = np.asarray(q, dtype=float)
    x = grid.take(field, rows, q)
    xm = grid.take(field, rows, q - 1)
    return np.where(q % 4 == 0, x, x - xm)


def _ttm(grid: _Grid, field: str, rows: np.ndarray, q) -> np.ndarray:
    """``X(q)`` in Q4, else ``X(q) + X(prev Dec) - X(q-4)``."""
    q = np.asarray(q, dtype=float)
    x = grid.take(field, rows, q)
    dec = (np.floor(q / 4) - 1) * 4 + 3
    xd = grid.take(field, rows, dec)
    xm = grid.take(field, rows, q - 4)
    return np.where(q % 4 == 3, x, x + xd - xm)


def _sq_ap(grid: _Grid, rows: np.ndarray, q) -> np.ndarray:
    return _sq(grid, "ni", rows, q) - _sq(grid, "extra_item", rows, q)


def _ttm_ap(grid: _Grid, rows: np.ndarray, q) -> np.ndarray:
    return _ttm(grid, "ni", rows, q) - _ttm(grid, "extra_item", rows, q)


# ------------------------------------------------------------------- results --
@dataclass
class FundamentalSnapshot:
    """One signal date's usable financial image, indexed by unified code."""

    q: pd.Series                 # anchor report period (Timestamp)
    metrics: pd.DataFrame        # m1 m2 m3 q1 q2 q3 g1 g2 bad_sync
    value: pd.DataFrame          # ni_ttm tr_ttm equity (raw numerators)
    cash_dividend: pd.Series     # cash amount over (s - 1y, s]; NaN = missing


# --------------------------------------------------------------------- model --
class Fundamentals:
    """Version-aware financial reader; build once, call :meth:`snapshot` per date."""

    def __init__(self, financials: pd.DataFrame, dividends: pd.DataFrame | None = None):
        self._rows = self._prepare(financials)
        self._dividends = self._prepare_dividends(dividends)

    # -- preparation --------------------------------------------------------
    @staticmethod
    def _prepare(fin: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in REQUIRED_FIN_COLUMNS if c not in fin.columns]
        if missing:
            raise ValueError(f"financials is missing columns: {missing}")
        df = fin.copy()
        for c in FIN_ITEMS:
            if c not in df.columns:
                df[c] = np.nan
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["code"] = df["code"].astype(str)
        df["report_period"] = pd.to_datetime(df["report_period"], errors="coerce")
        df["announce_date"] = pd.to_datetime(df["announce_date"], errors="coerce")

        if "actual_announce_date" in df.columns:
            actual = pd.to_datetime(df["actual_announce_date"], errors="coerce")
            # spec 2.1: with both dates, disclosure is the later one and the
            # actual date must be present.
            df["announce_date"] = np.maximum(df["announce_date"], actual)
            df.loc[actual.isna(), "announce_date"] = pd.NaT

        df = df[df["code"].ne("") & _valid_periods(df["report_period"])]
        df = df[df["announce_date"].notna()]
        df = df[df["announce_date"] >= df["report_period"]]
        if "freq" in df.columns and df["freq"].notna().any():
            keep = df["freq"].astype(str).str.lower().isin(_CUMULATIVE_VALUES)
            df = df[keep | df["freq"].isna()]
        if "scope" in df.columns and df["scope"].notna().any():
            keep = df["scope"].astype(str).str.lower().isin(_CONSOLIDATED_VALUES)
            df = df[keep | df["scope"].isna()]

        df["qidx"] = (df["report_period"].dt.year * 4
                      + (df["report_period"].dt.month - 1) // 3).astype("int64")
        df["period"] = df["report_period"]
        df["announce"] = df["announce_date"]

        # Collapse rows that share code/period/announce date.  A field survives
        # only when every record on that date carries the same single value.
        group = df.groupby(["code", "qidx", "announce"], sort=False)
        n_rows = group.size().rename("_n")
        agg = pd.DataFrame(index=n_rows.index)
        for f in FIN_ITEMS:
            nun = group[f].nunique(dropna=True)
            cnt = group[f].count()
            first = group[f].first()
            agg[f] = first.where((nun == 1) & (cnt == n_rows))
        agg = agg.join(n_rows)
        agg = agg.reset_index()
        agg["period"] = quarter_ends(agg["qidx"].to_numpy())
        agg["income"] = agg[list(INCOME_ITEMS)].notna().any(axis=1)
        agg["balance"] = agg[list(BALANCE_ITEMS)].notna().any(axis=1)
        return agg.sort_values(["announce", "code", "qidx"], kind="mergesort")

    @staticmethod
    def _prepare_dividends(dv: pd.DataFrame | None) -> pd.DataFrame:
        if dv is None or dv.empty:
            return pd.DataFrame(columns=["code", "ex_date", "announce_date",
                                         "cash_total", "report_period"])
        df = dv.copy()
        df["code"] = df["code"].astype(str)
        df["ex_date"] = pd.to_datetime(df["ex_date"], errors="coerce")
        df["announce_date"] = pd.to_datetime(df["announce_date"], errors="coerce")
        df["cash_total"] = pd.to_numeric(df["cash_total"], errors="coerce")
        for c in ("cash_total", "ex_date"):
            df = df[df[c].notna()]
        if "report_period" not in df.columns:
            df["report_period"] = pd.NaT
        df["report_period"] = pd.to_datetime(df["report_period"], errors="coerce")
        return df

    # -- public API ---------------------------------------------------------
    def snapshot(self, s) -> FundamentalSnapshot:
        s = pd.Timestamp(s)
        rows = self._rows
        if rows.empty:
            empty = pd.DataFrame(index=pd.Index([], name="code"))
            return FundamentalSnapshot(pd.Series(dtype="datetime64[ns]"),
                                       empty, empty,
                                       pd.Series(dtype=float))

        announced = rows[rows["announce"].to_numpy() < s]
        early = announced.drop_duplicates(["code", "qidx"], keep="first")
        lo = s - pd.DateOffset(years=1)

        anchor = early.loc[early["income"] & (early["period"] >= lo),
                           ["code", "qidx"]].groupby("code")["qidx"].max()
        codes = np.sort(anchor.index.to_numpy())
        q_now = int(quarter_index(s))
        qmax = q_now
        qmin = qmax - 12

        frame = early[early["code"].isin(codes) & early["qidx"].between(qmin, qmax)]
        grid = _build_grid(frame, FIN_ITEMS, codes, qmin, qmax)
        rows_pos = np.arange(len(codes))
        qv = anchor.reindex(codes).to_numpy(dtype=float)

        metrics = pd.DataFrame(_core_metrics(grid, rows_pos, qv), index=codes)

        # Composite value: latest disclosed versions, periods within 3 years.
        latest = announced[announced["period"] >= s - pd.DateOffset(years=3)]
        latest = latest.drop_duplicates(["code", "qidx"], keep="last")
        recent = latest[latest["period"] >= lo]
        q_inc = recent.loc[recent["income"], ["code", "qidx"]].groupby("code")["qidx"].max()
        q_bal = recent.loc[recent["balance"], ["code", "qidx"]].groupby("code")["qidx"].max()
        v_codes = np.sort(q_inc.index.union(q_bal.index).to_numpy())
        if v_codes.size:
            v_frame = latest[latest["code"].isin(v_codes)
                             & latest["qidx"].between(qmin, qmax)]
            v_grid = _build_grid(v_frame, FIN_ITEMS, v_codes, qmin, qmax)
            v_rows = np.arange(len(v_codes))
            qi = q_inc.reindex(v_codes).to_numpy(dtype=float)
            qb = q_bal.reindex(v_codes).to_numpy(dtype=float)
            value = pd.DataFrame(
                {
                    "ni_ttm": _ttm(v_grid, "ni", v_rows, qi),
                    "tr_ttm": _ttm(v_grid, "total_revenue", v_rows, qi),
                    "equity": v_grid.take("equity", v_rows, qb),
                },
                index=v_codes,
            )
        else:
            value = pd.DataFrame(index=v_codes, columns=["ni_ttm", "tr_ttm", "equity"],
                                 dtype=float)

        return FundamentalSnapshot(
            q=pd.Series(quarter_ends(qv), index=codes),
            metrics=metrics,
            value=value,
            cash_dividend=self._dividend_cash(s),
        )

    def _dividend_cash(self, s: pd.Timestamp) -> pd.Series:
        dv = self._dividends
        if dv.empty:
            return pd.Series(dtype=float)
        lo = s - pd.DateOffset(years=1)
        win = dv[(dv["ex_date"] > lo) & (dv["ex_date"] <= s)]
        if win.empty:
            return pd.Series(dtype=float)

        has_period = win["report_period"].notna().any()
        keys = ["code", "report_period", "ex_date"] if has_period else ["code", "ex_date"]
        group = win.groupby(keys, dropna=False)
        cash = group["cash_total"].first()
        n_rows = group.size()
        n_cash = group["cash_total"].count()
        n_uniq = group["cash_total"].nunique(dropna=True)
        n_ann = group["announce_date"].count()
        ann_max = group["announce_date"].max()
        # Conflicting or missing terms make the event unusable; a missing/late
        # implementation announcement makes the whole stock's D missing.
        event_ok = (n_cash == n_rows) & (n_uniq == 1) & cash.notna()
        code_ok = (n_ann == n_rows) & ann_max.le(s)
        usable = cash.where(event_ok)
        usable = usable.where(code_ok.reindex(usable.index).fillna(False))
        out = usable.groupby(level=0).sum(min_count=1)
        return out.rename("cash_dividend")


def _core_metrics(grid: _Grid, rows: np.ndarray, q: np.ndarray) -> dict:
    """Spec 5.1, 5.2, 6.3 and 6.4 raw values, computed on one quarter anchor."""
    sq_ap_q = _sq_ap(grid, rows, q)
    sq_ap_qm1 = _sq_ap(grid, rows, q - 1)
    sq_ap_qm4 = _sq_ap(grid, rows, q - 4)
    sq_ap_qm5 = _sq_ap(grid, rows, q - 5)
    dap_q = sq_ap_q - sq_ap_qm4
    dap_qm1 = sq_ap_qm1 - sq_ap_qm5

    asset_q = grid.take("asset", rows, q)
    asset_qm4 = grid.take("asset", rows, q - 4)
    equity_q = grid.take("equity", rows, q)
    equity_qm1 = grid.take("equity", rows, q - 1)
    equity_qm2 = grid.take("equity", rows, q - 2)
    equity_qm4 = grid.take("equity", rows, q - 4)
    equity_qm5 = grid.take("equity", rows, q - 5)

    m1 = _pdiv(dap_q - dap_qm1, asset_qm4)

    sq_rev_q = _sq(grid, "revenue", rows, q)
    sq_cost_q = _sq(grid, "cost", rows, q)
    sq_rev_qm4 = _sq(grid, "revenue", rows, q - 4)
    sq_cost_qm4 = _sq(grid, "cost", rows, q - 4)
    gm_sq_q = _pdiv(sq_rev_q - sq_cost_q, sq_rev_q)
    gm_sq_qm4 = _pdiv(sq_rev_qm4 - sq_cost_qm4, sq_rev_qm4)
    m2 = gm_sq_q - gm_sq_qm4

    # E_avg(q - j) = (EQUITY(q - j) + EQUITY(q - j - 4)) / 2, both legs positive.
    eavg_q = _avg_positive(equity_q, equity_qm4)
    eavg_qm1 = _avg_positive(equity_qm1, equity_qm5)
    roe_d_q = _pdiv(_ttm_ap(grid, rows, q), eavg_q)
    roe_d_qm1 = _pdiv(_ttm_ap(grid, rows, q - 1), eavg_qm1)
    m3 = roe_d_q - roe_d_qm1

    avg_asset = _avg_positive(asset_q, asset_qm4)
    gross_ttm = _ttm(grid, "revenue", rows, q) - _ttm(grid, "cost", rows, q)
    q2 = _pdiv(gross_ttm, avg_asset)
    q3 = _pdiv(_ttm(grid, "ocf", rows, q), avg_asset)

    g1 = _pdiv(dap_q, asset_qm4)
    ttm_tr_q = _ttm(grid, "total_revenue", rows, q)
    ttm_tr_qm4 = _ttm(grid, "total_revenue", rows, q - 4)
    g2 = _pdiv(ttm_tr_q, ttm_tr_qm4) - 1.0

    # Synchronous deterioration (spec 5.2): cumulative gross margin down and
    # parent-company ROE down for two consecutive quarter-on-quarter steps.
    gm_cum_q = 1.0 - _pdiv(grid.take("cost", rows, q), grid.take("revenue", rows, q))
    gm_cum_qm1 = 1.0 - _pdiv(grid.take("cost", rows, q - 1),
                             grid.take("revenue", rows, q - 1))
    roe_n_q = _pdiv(_ttm(grid, "ni", rows, q), equity_q)
    roe_n_qm1 = _pdiv(_ttm(grid, "ni", rows, q - 1), equity_qm1)
    roe_n_qm2 = _pdiv(_ttm(grid, "ni", rows, q - 2), equity_qm2)
    bad_sync = (gm_cum_q < gm_cum_qm1) & (roe_n_q < roe_n_qm1) & (roe_n_qm1 < roe_n_qm2)

    return {
        "m1": m1, "m2": m2, "m3": m3,
        "q1": roe_d_q, "q2": q2, "q3": q3,
        "g1": g1, "g2": g2,
        "bad_sync": bad_sync,
    }


__all__ = ["Fundamentals", "FundamentalSnapshot", "quarter_index", "quarter_ends"]
