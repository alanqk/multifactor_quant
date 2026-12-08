"""Daily replay of the shared 20-name book in two accounts (spec 11-12).

The full-position account (target 100%) produces the fee-paid daily return used
for the 60-day volatility; the risk-control account trades the same list at
``q_next / 20`` per name.  Both keep their own cash, positions, pending orders
and fees, and both use the same execution restrictions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ashare.data import AshareData
from ashare.schema import (BUY_GUARD, HALT_DAYS, N_STOCKS, PRICE_LIMIT_EPS,
                           TRADING_DAYS_PER_YEAR, StrategyParams, PARAMS)


@dataclass
class Plan:
    signal_date: pd.Timestamp
    names: list[str]


@dataclass
class AccountResult:
    nav: pd.Series
    ret: pd.Series
    actual: pd.Series
    cash: pd.Series
    target: pd.Series
    fee: pd.Series
    turnover: pd.Series
    writeoff: pd.Series


@dataclass
class RunResult:
    full: AccountResult
    risk: AccountResult
    exposure: pd.DataFrame          # monthly: vol, q_raw, q_next
    daily_orders: pd.DataFrame = field(default_factory=pd.DataFrame)


class _Account:
    __slots__ = ("cash", "hold", "buy", "sell", "nav", "target", "writeoff")

    def __init__(self, n: int):
        self.cash = 1.0
        self.hold = np.zeros(n)
        self.buy = np.zeros(n)
        self.sell = np.zeros(n)
        self.nav = 1.0
        self.target = 0.0
        self.writeoff = 0.0


def run(md: AshareData, plan: dict[pd.Timestamp, Plan], start,
        end=None, params: StrategyParams = PARAMS,
        n_stocks: int = N_STOCKS) -> RunResult:
    cal = md.calendar
    codes = md.close.columns
    n = len(codes)
    pos = {c: i for i, c in enumerate(codes)}

    start_loc = int(cal.get_loc(pd.Timestamp(start)))
    end_loc = int(cal.get_loc(pd.Timestamp(end))) if end is not None else len(cal) - 1
    index = cal[start_loc:end_loc + 1]

    sec = md.securities.drop_duplicates("code").set_index("code").reindex(codes)
    if "delist_date" in sec.columns:
        delist = pd.to_datetime(sec["delist_date"], errors="coerce").to_numpy(
            dtype="datetime64[ns]")
    else:
        delist = np.full(n, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")

    f = float(params.cost_one_way)
    halts = {pd.Timestamp(d) for d in HALT_DAYS}
    accounts = {"full": _Account(n), "risk": _Account(n)}
    records = {name: {k: [] for k in ("nav", "ret", "actual", "cash", "target",
                                      "fee", "turnover", "writeoff")}
               for name in accounts}

    ret_hist = np.full(len(cal), np.nan)
    monthly = []
    prev_nav = {"full": 1.0, "risk": 1.0}

    for i in range(start_loc, end_loc + 1):
        day = cal[i]
        ret = md.returns.iloc[i].to_numpy(dtype=float)
        g = np.where(np.isfinite(ret), 1.0 + ret, 1.0)
        buy_ok, sell_ok = _trade_flags(md, i, day, halts, ret)

        for name, acc in accounts.items():
            due = (delist <= np.datetime64(day)) & ((acc.hold > 0) | (acc.buy > 0)
                                                    | (acc.sell > 0))
            acc.writeoff = float(acc.hold[due].sum())
            acc.hold[due] = 0.0
            acc.buy[due] = 0.0
            acc.sell[due] = 0.0

        if day in plan:
            info = plan[day]
            q, vol, q_raw = _target_exposure(ret_hist, start_loc, cal,
                                             info.signal_date, params)
            monthly.append({"exec_date": day, "signal_date": info.signal_date,
                            "vol": vol, "q_raw": q_raw, "q_next": q,
                            "names": len(info.names)})
            p_full = _target_vector(info.names, pos, n, 1.0, n_stocks)
            p_risk = _target_vector(info.names, pos, n, q, n_stocks)
            accounts["full"].target = 1.0
            accounts["risk"].target = q
            _reset(accounts["full"], p_full, f)
            _reset(accounts["risk"], p_risk, f)

        # Step 3: reserve budget from the pending buys before today's move.
        required = {name: float(acc.buy.sum()) * (1.0 + BUY_GUARD) * (1.0 + f)
                    for name, acc in accounts.items()}

        for name, acc in accounts.items():
            rec = records[name]
            acc.hold *= g
            acc.buy *= g
            acc.sell *= g
            assets = acc.cash + float(acc.hold.sum())

            sells = np.minimum(acc.sell, acc.hold) * sell_ok
            acc.hold -= sells
            acc.sell -= sells
            sold = float(sells.sum())
            acc.cash += sold * (1.0 - f)

            if required[name] > 0:
                scale = min(1.0, max(acc.cash, 0.0) / required[name])
            else:
                scale = min(1.0, max(acc.cash, 0.0))
            guard = g <= 1.0 + BUY_GUARD + 1e-10
            buys = acc.buy * scale * buy_ok * guard
            acc.hold += buys
            acc.buy = np.maximum(acc.buy - buys, 0.0)
            bought = float(buys.sum())
            acc.cash -= bought * (1.0 + f)

            nav = acc.cash + float(acc.hold.sum())
            daily = nav / prev_nav[name] - 1.0 if prev_nav[name] > 0 else np.nan
            prev_nav[name] = nav
            acc.nav = nav
            rec["nav"].append(nav)
            rec["ret"].append(daily)
            rec["actual"].append(float(acc.hold.sum()) / nav if nav > 0 else np.nan)
            rec["cash"].append(acc.cash)
            rec["target"].append(acc.target)
            rec["fee"].append((sold + bought) * f)
            rec["turnover"].append((sold + bought) / assets / 2.0 if assets > 0 else np.nan)
            rec["writeoff"].append(acc.writeoff)
            if name == "full":
                ret_hist[i] = daily

    return RunResult(
        full=_result(records["full"], index),
        risk=_result(records["risk"], index),
        exposure=pd.DataFrame(monthly),
    )


def _result(rec: dict, index: pd.DatetimeIndex) -> AccountResult:
    return AccountResult(**{k: pd.Series(v, index=index) for k, v in rec.items()})


def _target_vector(names, pos: dict, n: int, exposure: float,
                   n_stocks: int) -> np.ndarray:
    p = np.zeros(n)
    if exposure <= 0 or not names:
        return p
    weight = exposure / float(n_stocks)
    for code in names:
        j = pos.get(code)
        if j is not None:
            p[j] = weight
    return p


def _reset(acc: _Account, p: np.ndarray, f: float) -> None:
    """Overwrite pending orders from the current target (five fee iterations)."""
    a0 = acc.cash + float(acc.hold.sum())
    a = a0
    for _ in range(5):
        a = a0 - f * float(np.abs(p * a - acc.hold).sum())
    delta = p * a - acc.hold
    acc.buy = np.maximum(delta, 0.0)
    acc.sell = np.maximum(-delta, 0.0)


def _target_exposure(ret_hist: np.ndarray, start_loc: int, cal: pd.DatetimeIndex,
                     signal_date: pd.Timestamp,
                     params: StrategyParams) -> tuple[float, float, float]:
    """60-session volatility at the signal close -> next month's exposure."""
    j = int(cal.get_loc(pd.Timestamp(signal_date)))
    if j + 1 - start_loc < params.vol_window:
        return 1.0, np.nan, np.nan
    window = ret_hist[j - params.vol_window + 1:j + 1]
    if not np.isfinite(window).all():
        return 1.0, np.nan, np.nan
    vol = float(window.std(ddof=1)) * np.sqrt(TRADING_DAYS_PER_YEAR)
    if not np.isfinite(vol) or vol <= 0:
        return 1.0, vol, np.nan
    raw = min(max(params.target_vol / vol, params.exposure_min), params.exposure_max)
    q = float(np.floor(raw / params.exposure_step + 0.5) * params.exposure_step)
    q = min(max(q, params.exposure_min), params.exposure_max)
    return q, vol, raw


def _trade_flags(md: AshareData, i: int, day: pd.Timestamp,
                 halts: set, ret: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    close = md.close.iloc[i].to_numpy(dtype=float)
    pre = md.preclose.iloc[i].to_numpy(dtype=float)
    volume = md.volume.iloc[i].to_numpy(dtype=float)
    up = md.limit_up.iloc[i].to_numpy(dtype=float)
    down = md.limit_down.iloc[i].to_numpy(dtype=float)
    status = md.status.iloc[i].to_numpy(dtype=float)

    tradable = np.isfinite(close) & (close > 0) & np.isfinite(volume) & (volume > 0)
    buy = tradable.copy()
    sell = tradable.copy()

    if ret is not None:
        # A buy also needs the previous valid adjusted price in today's basis.
        buy &= np.isfinite(ret)

    up_ok = np.isfinite(up) & (up > 0)
    down_ok = np.isfinite(down) & (down > 0)
    buy &= ~(up_ok & (close >= up - PRICE_LIMIT_EPS))
    sell &= ~(down_ok & (close <= down + PRICE_LIMIT_EPS))

    buy &= ~np.isin(status, (2.0, 3.0))
    sell &= ~np.isin(status, (5.0, 6.0))
    known = np.isin(status, (0.0, 1.0, 2.0, 3.0, 5.0, 6.0))

    fallback_buy = (~up_ok) & (~known)
    fallback_sell = (~down_ok) & (~known)
    if fallback_buy.any() or fallback_sell.any():
        for pct in (0.05, 0.10, 0.20, 0.30):
            upper = np.floor(pre * (1.0 + pct) * 100.0 + 0.50000001) / 100.0
            lower = np.floor(pre * (1.0 - pct) * 100.0 + 0.50000001) / 100.0
            buy &= ~(fallback_buy & np.isfinite(upper)
                     & (np.abs(close - upper) <= 1e-5))
            sell &= ~(fallback_sell & np.isfinite(lower)
                      & (np.abs(close - lower) <= 1e-5))

    if day in halts:
        buy[:] = False
        sell[:] = False
    return buy, sell


__all__ = ["run", "Plan", "RunResult", "AccountResult"]
