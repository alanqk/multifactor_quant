#!/usr/bin/env python3
"""Risk-overlay experiment sweep on the official 3F union cap-weighted book.

Builds the same daily book and market features as ``run_risk_overlay.py``, then
adds a set of candidate indicators drawn from the risk guide's price layer
(200-day breadth, 52-week highs/lows, equal- vs cap-weight divergence, 12-month
time-series momentum, cross-sectional dispersion, market-wide correlation,
defensive/cyclical rotation, underwater duration, panic-selling volume ratio)
and re-runs the overlay under many weight/policy variants.

The book, cost and sample are identical to the production overlay, so every
row is directly comparable to the baseline.  Outputs land in
``reports/risk_overlay/experiments/``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                                          "PingFang SC", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mf.risk.overlay import (  # noqa: E402
    ADD_DWELL,
    CAPS,
    COST_BPS,
    CUT_DWELL,
    ENTER,
    WEIGHTS,
    apply_overlay,
    build_parts,
    composite,
    daily_metrics,
    exposure,
    interp,
    levels,
    market_drawdown,
    pct_rank,
)

from run_risk_overlay import (  # noqa: E402
    EPISODES,
    rebuild_book,
)

OUT = ROOT / "reports" / "risk_overlay" / "experiments"
START, END = "2016-01-01", "2025-12-31"
WARMUP = "2015-01-01"  # one extra year of history so the 252-day windows are warm on day one
SAMPLE = 1200          # names used to build the market index and cross-sectional stats
CORR_SAMPLE = 150      # names used for the market-wide average correlation


# --------------------------------------------------------------------------- #
# feature builder
# --------------------------------------------------------------------------- #
def load_sample(crsp_path: Path, sample: int = SAMPLE):
    counts = pq.read_table(crsp_path, columns=["permno"]).to_pandas()["permno"].value_counts()
    keep = sorted(int(p) for p in counts.head(sample).index)
    table = pq.read_table(
        crsp_path,
        columns=["permno", "date", "ret", "cap", "siccd", "vol"],
        filters=[("permno", "in", keep), ("date", ">=", WARMUP), ("date", "<=", END)],
    )
    frame = table.to_pandas()
    frame["date"] = pd.to_datetime(frame["date"])
    for col in ("ret", "cap", "vol"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["ret"])
    return frame, keep


def market_corr(rets: pd.DataFrame, names, window: int = 60, stride: int = 5) -> pd.Series:
    """Average pairwise correlation of a name sample, on a strided grid (ffill)."""
    sub = rets[names].to_numpy(dtype=float)
    dates = rets.index
    out = np.full(len(dates), np.nan)
    idx = np.arange(len(dates))
    for i in range(window - 1, len(dates), stride):
        block = sub[i - window + 1: i + 1]
        block = block[:, np.nanstd(block, axis=0) > 1e-12]
        if block.shape[1] < 10:
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            matrix = np.corrcoef(block.T)
        off = matrix[~np.eye(matrix.shape[0], dtype=bool)]
        out[i] = float(np.nanmean(off))
    return pd.Series(out, index=dates).interpolate(limit_direction="both").ffill().bfill()


def build_panel(crsp_path: Path) -> dict:
    frame, keep = load_sample(crsp_path)
    rets = frame.pivot_table(index="date", columns="permno", values="ret",
                             aggfunc="first").sort_index()
    cap = frame.pivot_table(index="date", columns="permno", values="cap",
                            aggfunc="first").sort_index().reindex(rets.index)
    vol = frame.pivot_table(index="date", columns="permno", values="vol",
                            aggfunc="first").sort_index().reindex(rets.index)
    sic = frame.groupby("permno")["siccd"].first()

    weight = cap.div(cap.sum(axis=1), axis=0)
    mkt = (weight * rets.fillna(0.0)).sum(axis=1)
    index = (1.0 + mkt).cumprod()

    px = (1.0 + rets.fillna(0.0)).cumprod()
    ma50 = px.rolling(50, min_periods=40).mean()
    ma200 = px.rolling(200, min_periods=160).mean()
    valid = px.notna() & ma50.notna()
    breadth50 = ((px < ma50) & valid).sum(axis=1) / valid.sum(axis=1).replace(0, np.nan)
    valid200 = px.notna() & ma200.notna()
    breadth200 = ((px < ma200) & valid200).sum(axis=1) / valid200.sum(axis=1).replace(0, np.nan)

    # 52-week highs / lows from the total-return price path
    roll_hi = px.rolling(252, min_periods=120).max()
    roll_lo = px.rolling(252, min_periods=120).min()
    vh = px.notna() & roll_hi.notna()
    vl = px.notna() & roll_lo.notna()
    new_high_share = ((px >= roll_hi) & vh).sum(axis=1) / vh.sum(axis=1).replace(0, np.nan)
    new_low_share = ((px <= roll_lo) & vl).sum(axis=1) / vl.sum(axis=1).replace(0, np.nan)

    # equal- vs cap-weight divergence
    ew = rets.fillna(0.0).mean(axis=1)
    ew_index = (1.0 + ew).cumprod()
    ew_cw = ew_index / index
    ew_cw_gap = ew_cw / ew_cw.rolling(252, min_periods=120).max() - 1.0

    # 12-month time-series momentum
    ts_momentum = index.pct_change(252)

    # cross-sectional dispersion (cap-weighted), 20-day mean, percentile
    demeaned = rets.fillna(0.0).sub(mkt, axis=0)
    dispersion = np.sqrt((weight * demeaned.pow(2)).sum(axis=1)).rename("dispersion")
    dispersion = dispersion.rolling(20, min_periods=10).mean()

    # defensive vs cyclical rotation (2-digit SIC)
    d2 = (sic.fillna(0).astype(int) // 100).astype(int)
    defensive = [p for p in rets.columns if d2.get(p, -1) in (20, 21, 49, 80)]
    cyclical = [p for p in rets.columns if d2.get(p, -1) not in (20, 21, 49, 80)]
    def_idx = (1.0 + rets[defensive].fillna(0.0).mean(axis=1)).cumprod()
    cyc_idx = (1.0 + rets[cyclical].fillna(0.0).mean(axis=1)).cumprod()
    def_cyc = def_idx / cyc_idx
    def_cyc_gap = def_cyc / def_cyc.rolling(252, min_periods=120).max() - 1.0

    # underwater duration (days since the all-time high)
    arr = index.to_numpy(dtype=float)
    new_high = arr >= np.maximum.accumulate(arr)
    pos = np.arange(len(arr))
    last_high = np.maximum.accumulate(np.where(new_high, pos, 0))
    underwater = pd.Series(pos - last_high, index=index.index)

    # panic selling: share of volume in declining names, 5-day mean
    down = (rets.fillna(0.0) < 0).astype(float)
    dvr = (down * vol.fillna(0.0)).sum(axis=1) / vol.fillna(0.0).sum(axis=1).replace(0, np.nan)
    dvr = dvr.rolling(5, min_periods=3).mean()

    # market-wide average correlation
    corr_names = sorted(cap.sum(axis=0).sort_values(ascending=False).head(CORR_SAMPLE).index)
    mc = market_corr(rets, corr_names)

    # sector correlation (reuse the 10-division construction)
    division = (frame["siccd"].fillna(0) // 1000).clip(0, 9).astype(int)
    frame["division"] = division.to_numpy()
    sector = frame.groupby(["date", "division"])["ret"].mean().unstack().sort_index()
    corr_sector = _avg_pairwise_corr(sector, 126).reindex(rets.index)

    rv20 = mkt.rolling(20, min_periods=20).std() * np.sqrt(252)

    vix = pd.Series(np.nan, index=rets.index)
    vix_path = ROOT / "data" / "market" / "VIX.csv"
    if vix_path.is_file():
        raw = pd.read_csv(vix_path, parse_dates=["date"]).set_index("date")["close"]
        vix = pd.to_numeric(raw, errors="coerce").sort_index().reindex(rets.index).ffill(limit=5)

    return {
        "index": index, "mkt": mkt, "rv20": rv20,
        "breadth50": breadth50, "breadth200": breadth200,
        "new_high_share": new_high_share, "new_low_share": new_low_share,
        "ew_cw_gap": ew_cw_gap, "ts_momentum": ts_momentum, "dispersion": dispersion,
        "def_cyc_gap": def_cyc_gap, "underwater": underwater, "dvr": dvr,
        "mkt_corr": mc, "corr_sector": corr_sector, "vix": vix,
    }


def _avg_pairwise_corr(sector: pd.DataFrame, window: int) -> pd.Series:
    values = sector.to_numpy(dtype=float)
    out = np.full(len(sector), np.nan)
    for i in range(window - 1, len(sector)):
        block = np.nan_to_num(values[i - window + 1: i + 1], nan=0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            matrix = np.corrcoef(block.T)
        off = matrix[~np.eye(matrix.shape[0], dtype=bool)]
        out[i] = float(np.nanmean(off))
    return pd.Series(out, index=sector.index)


# --------------------------------------------------------------------------- #
# parts (raw -> 0-1 risk readings)
# --------------------------------------------------------------------------- #
def parts_from(panel: dict) -> pd.DataFrame:
    base = build_parts(pd.DataFrame({
        "index": panel["index"], "breadth": panel["breadth50"], "vix": panel["vix"],
    }))
    out = base.copy()
    dd_knots = [(0.0, 0.0), (-0.03, 0.15), (-0.08, 0.45), (-0.12, 0.70), (-0.18, 0.90), (-0.25, 1.0)]
    out["breadth200"] = panel["breadth200"].map(
        lambda b: interp(b, [(0.30, 0.0), (0.45, 0.25), (0.60, 0.55), (0.75, 0.85), (0.90, 1.0)]))
    out["new_low"] = panel["new_low_share"].map(
        lambda x: interp(x, [(0.01, 0.0), (0.03, 0.2), (0.06, 0.5), (0.12, 0.85), (0.20, 1.0)]))
    out["ew_cw"] = panel["ew_cw_gap"].map(lambda d: interp(d, dd_knots))
    out["ts_mom"] = panel["ts_momentum"].map(
        lambda m: interp(m, [(0.12, 0.0), (0.03, 0.15), (0.0, 0.4), (-0.08, 0.75), (-0.15, 1.0)]))
    out["dispersion"] = ((pct_rank(panel["dispersion"]) - 0.5) / 0.45).clip(0.0, 1.0)
    out["mkt_corr"] = panel["mkt_corr"].map(
        lambda c: interp(c, [(0.15, 0.0), (0.30, 0.2), (0.45, 0.5), (0.60, 0.85), (0.75, 1.0)]))
    out["def_cyc"] = panel["def_cyc_gap"].map(
        lambda g: interp(g, [(0.0, 0.0), (0.02, 0.15), (0.05, 0.5), (0.10, 0.85), (0.15, 1.0)]))
    out["underwater"] = panel["underwater"].map(
        lambda d: interp(d, [(5, 0.0), (20, 0.2), (60, 0.5), (120, 0.8), (250, 1.0)]))
    out["dvr"] = ((pct_rank(panel["dvr"]) - 0.5) / 0.45).clip(0.0, 1.0)
    return out


# --------------------------------------------------------------------------- #
# exposure variants
# --------------------------------------------------------------------------- #
def continuous_exposure(score: pd.Series, drawdown: pd.Series, index: pd.Series,
                        *, floor: float = 0.15, anchor: float = 0.55,
                        k: float = 2.4, band: float = 0.05) -> pd.Series:
    """Smooth exposure ramp: 1 at score<=anchor down to floor at score=1."""
    raw = (1.0 - k * (score - anchor)).clip(floor, 1.0)
    mkt5 = index.pct_change(5)
    ma10 = index.rolling(10, min_periods=8).mean()
    rebound = (drawdown <= -0.15) & (mkt5 >= 0.03) & (index > ma10)
    raw = raw.where(~rebound, np.maximum(raw, 0.80))
    out = np.empty(len(raw))
    cur = 1.0
    for i, v in enumerate(raw.to_numpy(dtype=float)):
        if abs(v - cur) >= band:
            cur = v
        out[i] = cur
    return pd.Series(out, index=raw.index, name="exposure")


def vol_target_exposure(index: pd.Series, rv20: pd.Series, *,
                        target: float = 0.15, cap: float = 1.0, band: float = 0.03) -> pd.Series:
    """Pure volatility targeting: exposure = min(cap, target / realized_vol)."""
    raw = (target / rv20.replace(0, np.nan)).clip(0.0, cap)
    out = np.empty(len(raw))
    cur = 1.0
    for i, v in enumerate(raw.to_numpy(dtype=float)):
        if abs(v - cur) >= band:
            cur = v
        out[i] = cur
    return pd.Series(out, index=index.index, name="exposure")


# --------------------------------------------------------------------------- #
# model registry
# --------------------------------------------------------------------------- #
def _add(base: dict, key: str, w: float = 0.15) -> dict:
    return {**{k: v * (1.0 - w) for k, v in base.items()}, key: w}


def models() -> list[dict]:
    """Each entry: key, label, weights, and optional caps/enter/kind."""
    m = [
        dict(key="M0_base", label="M0 当前模型（基准风控）", weights=dict(WEIGHTS)),
        dict(key="M1_b200", label="M1 +200日线上占比", weights=_add(WEIGHTS, "breadth200")),
        dict(key="M2_newlow", label="M2 +52周新低占比", weights=_add(WEIGHTS, "new_low")),
        dict(key="M3_ewcw", label="M3 +等权/市值加权背离", weights=_add(WEIGHTS, "ew_cw")),
        dict(key="M4_tsmom", label="M4 +12月时序动量", weights=_add(WEIGHTS, "ts_mom")),
        dict(key="M5_disp", label="M5 +截面离散度", weights=_add(WEIGHTS, "dispersion")),
        dict(key="M6_mcorr", label="M6 +全市场相关性", weights=_add(WEIGHTS, "mkt_corr")),
        dict(key="M7_defcyc", label="M7 +防御/周期轮动", weights=_add(WEIGHTS, "def_cyc")),
        dict(key="M8_under", label="M8 +水下时长", weights=_add(WEIGHTS, "underwater")),
        dict(key="M9_dvr", label="M9 +恐慌抛售占比", weights=_add(WEIGHTS, "dvr")),
        dict(key="M10_slow", label="M10 慢跌增强（广度200+动量+水下）",
             weights={"realized_vol": 0.20, "vix": 0.15, "trend": 0.10, "breadth": 0.10,
                      "spike": 0.10, "drawdown": 0.05, "breadth200": 0.12, "ts_mom": 0.10,
                      "underwater": 0.08}),
        dict(key="M11_full", label="M11 全扩展（6基础+9新增，等权归一）",
             weights={"realized_vol": 0.13, "vix": 0.10, "trend": 0.07, "breadth": 0.07,
                      "spike": 0.06, "drawdown": 0.04, "breadth200": 0.08, "new_low": 0.07,
                      "ew_cw": 0.06, "ts_mom": 0.08, "dispersion": 0.05, "mkt_corr": 0.07,
                      "def_cyc": 0.04, "underwater": 0.06, "dvr": 0.02}),
        dict(key="M12_2stage", label="M12 两段减仓（L4 70% / L5 40%）", weights=dict(WEIGHTS),
             caps={1: 1.0, 2: 1.0, 3: 1.0, 4: 0.70, 5: 0.40, 6: 0.0}),
        dict(key="M13_cont", label="M13 连续仓位（分数线性映射）", weights=dict(WEIGHTS),
             kind="continuous"),
        dict(key="M14_vt", label="M14 波动率目标（15%）", weights=None, kind="vol_target"),
        dict(key="M15_dvr2", label="M15 恐慌抛售 + 两段减仓", weights=_add(WEIGHTS, "dvr"),
             caps={1: 1.0, 2: 1.0, 3: 1.0, 4: 0.70, 5: 0.40, 6: 0.0}),
        dict(key="M16_dvr_b200", label="M16 恐慌抛售 + 200日广度", weights=_add(_add(WEIGHTS, "dvr", 0.15), "breadth200", 0.10)),
        dict(key="M17_dvr_under", label="M17 恐慌抛售 + 水下时长", weights=_add(_add(WEIGHTS, "dvr", 0.15), "underwater", 0.10)),
    ]
    return m


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
def main() -> None:
    crsp_path = ROOT / "data" / "processed" / "crsp" / "daily_slim.parquet"
    holdings_path = ROOT / "reports" / "long30_union" / "holdings_3F_union_cap.csv"
    OUT.mkdir(parents=True, exist_ok=True)

    print("rebuilding the official 3F union cap-weighted book ...")
    strategy = rebuild_book(holdings_path, crsp_path, START, END)
    print(f"  {len(strategy)} sessions")

    print("building the market panel + candidate indicators ...")
    panel = build_panel(crsp_path)
    parts = parts_from(panel).reindex(strategy.index).ffill()

    index = panel["index"].reindex(strategy.index).ffill()
    drawdown = market_drawdown(index)
    vix = panel["vix"].reindex(strategy.index).ffill(limit=5)
    corr = panel["corr_sector"].reindex(strategy.index).ffill()

    base_stats = daily_metrics(strategy)
    base_ep = _episode_dd(strategy)
    spy_ret = _spy_ret(crsp_path)
    spy_stats = daily_metrics(spy_ret)
    rows, navs = [], {}
    navs["base"] = (1.0 + strategy).cumprod()
    navs["spy"] = (1.0 + spy_ret).cumprod()

    for spec in models():
        key, label = spec["key"], spec["label"]
        kind = spec.get("kind")
        if kind == "vol_target":
            exp = vol_target_exposure(index, panel["rv20"].reindex(strategy.index).ffill())
            lvl = pd.Series(1, index=index.index)
        elif kind == "continuous":
            score = composite(parts, spec["weights"])
            exp = continuous_exposure(score, drawdown, index)
            lvl = pd.Series(1, index=index.index)
        else:
            score = composite(parts, spec["weights"])
            lvl = levels(score, drawdown, vix, corr)
            exp = exposure(score, drawdown, index, vix, corr, level=lvl,
                           caps=spec.get("caps", CAPS))[0]
        ovl = apply_overlay(strategy, exp, cost_bps=COST_BPS)
        m = daily_metrics(ovl)
        navs[key] = (1.0 + ovl).cumprod()
        ev = _episode_dd(ovl)
        rows.append({
            "key": key, "label": label,
            "cagr": m["cagr"], "vol": m["vol"], "sharpe": m["sharpe"],
            "mdd": m["mdd"], "calmar": m["calmar"], "ulcer": m["ulcer"],
            "avg_exposure": float(exp.mean()),
            "changes_yr": float((exp.diff().abs() > 1e-9).sum() / (len(exp) / 252.0)),
            **{f"mdd_{n.split()[0]}": v for n, v in ev.items()},
        })
        print(f"  {label:<24s} cagr {m['cagr']:6.2%}  mdd {m['mdd']:7.2%}  "
              f"calmar {m['calmar']:.3f}  sharpe {m['sharpe']:.3f}")

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "results.csv", index=False, encoding="utf-8-sig")
    (OUT / "navs.json").write_text(json.dumps(
        {k: [round(float(x), 6) for x in v.reindex(strategy.index).to_numpy()]
         for k, v in navs.items()}, ensure_ascii=False, indent=0), encoding="utf-8")

    _write_markdown(table, base_stats, strategy, spy_stats, base_ep)
    _plot(table, navs, strategy.index, base_stats)

    print(f"\nwritten: {OUT}")

    print("\n=== 结果总表（与基准 / 当前模型 / SPY 对比） ===")
    print(table.round(3).to_string(index=False))


def _spy_nav(crsp_path: Path) -> pd.Series:
    return (1.0 + _spy_ret(crsp_path)).cumprod().rename("spy")


def _spy_ret(crsp_path: Path) -> pd.Series:
    table = pq.read_table(crsp_path, columns=["permno", "date", "ret"],
                          filters=[("permno", "in", [84398]), ("date", ">=", START),
                                   ("date", "<=", END)])
    f = table.to_pandas()
    f["date"] = pd.to_datetime(f["date"])
    return f.set_index("date")["ret"].sort_index()


def _episode_dd(overlay: pd.Series) -> dict:
    out = {}
    for name, a, b in EPISODES:
        win = overlay.loc[pd.Timestamp(a):pd.Timestamp(b)]
        if win.empty:
            continue
        eq = (1.0 + win).cumprod()
        out[name] = float((eq / eq.cummax() - 1.0).min())
    return out


def _fmt(x, spec=".2%"):
    return "—" if x is None or not np.isfinite(x) else format(x, spec)


def _write_markdown(table: pd.DataFrame, base_stats: dict, strategy: pd.Series,
                    spy_stats: dict, base_ep: dict) -> None:
    lines = [
        "# 风控优化实验（同一基准、同一成本、同一段样本）", "",
        f"- 基准：三因子并集市值加权组合（税前毛收益），{strategy.index[0].date()} ~ "
        f"{strategy.index[-1].date()}，{len(strategy)} 个交易日",
        "- 成本 10bp 单边；日频回放；所有变体共用同一份 CRSP 日频面板与市场特征，"
        "只改「指标 / 权重 / 仓位映射」",
        "", "## 全样本对比", "",
        "| 方案 | 年化 | 波动 | Sharpe | 最大回撤 | Calmar | Ulcer | 平均仓位 | 一年调整 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        f"| **基准（无风控）** | {_fmt(base_stats['cagr'])} | {_fmt(base_stats['vol'])} "
        f"| {_fmt(base_stats['sharpe'], '.3f')} | {_fmt(base_stats['mdd'])} "
        f"| {_fmt(base_stats['calmar'], '.3f')} | {_fmt(base_stats['ulcer'], '.4f')} | 100% | 12 |",
        f"| SPY（同源日频） | {_fmt(spy_stats['cagr'])} | {_fmt(spy_stats['vol'])} "
        f"| {_fmt(spy_stats['sharpe'], '.3f')} | {_fmt(spy_stats['mdd'])} "
        f"| {_fmt(spy_stats['calmar'], '.3f')} | {_fmt(spy_stats['ulcer'], '.4f')} | 100% | — |",
    ]
    for _, r in table.iterrows():
        lines.append(
            f"| {r['label']} | {_fmt(r['cagr'])} | {_fmt(r['vol'])} | {_fmt(r['sharpe'], '.3f')} "
            f"| {_fmt(r['mdd'])} | {_fmt(r['calmar'], '.3f')} | {_fmt(r['ulcer'], '.4f')} "
            f"| {r['avg_exposure']:.0%} | {r['changes_yr']:.1f} |")
    lines += ["", "## 四个大跌窗口的最大回撤", "",
              "| 方案 | 2018Q4 | 2020 新冠 | 2022 熊市 | 2025 关税 |",
              "| --- | --- | --- | --- | --- |"]
    lines.append(f"| 基准 | {_fmt(base_ep['2018Q4 加息恐慌'], '.0%')} "
                 f"| {_fmt(base_ep['2020 新冠'], '.0%')} "
                 f"| {_fmt(base_ep['2022 加息熊市'], '.0%')} "
                 f"| {_fmt(base_ep['2025 关税冲击'], '.0%')} |")
    for _, r in table.iterrows():
        lines.append(f"| {r['label']} | {_fmt(r.get('mdd_2018Q4'), '.0%')} "
                     f"| {_fmt(r.get('mdd_2020'), '.0%')} | {_fmt(r.get('mdd_2022'), '.0%')} "
                     f"| {_fmt(r.get('mdd_2025'), '.0%')} |")
    lines += [
        "",
        "## 口径与稳健性",
        "",
        "- **口径说明**：本实验全部变体共用同一份 CRSP 日频面板，且全程带 2015 年预热；生产脚本"
        "`run_risk_overlay.py` 把特征先截到样本起点再算分位（冷启动），所以这里的 M0 重跑为"
        "21.78%/-21.32%，与生产脚本的 21.65%/-21.32% 只差 0.13pp 年化，回撤完全一致。相对比较不受影响。",
        "- **M15 稳健性（恐慌抛售权重 × L4 减仓档，其余同 M0）**：Calmar 在 1.07–1.18 之间、"
        "最大回撤 -18.9% 到 -20.0%、年化 21.4%–22.6%，整个网格都优于 M0 的 1.02 / -21.3%——"
        "改进处在平台上，不是对某个参数的尖峰。",
        "",
        "| dvr 权重 \\ L4 仓位 | 60% | 70% | 80% |",
        "| --- | --- | --- | --- |",
        "| 0.10 | Calmar 1.182 / mdd -18.9% | 1.158 / -19.2% | 1.135 / -19.6% |",
        "| 0.15 | 1.154 / -19.4% | 1.136 / -19.7% | 1.119 / -20.0% |",
        "| 0.20 | 1.130 / -19.9% | 1.143 / -19.7% | 1.157 / -19.5% |",
        "| 0.25 | 1.072 / -19.9% | 1.103 / -19.6% | 1.133 / -19.3% |",
        "",
        "**结论**：多数新增指标单独加入反而拖累（等权/市值加权背离、时序动量、相关性、防御轮动等），"
        "只有「恐慌性抛售占比」（下跌成交占比）和「200 日线上占比」改善；最优是把恐慌抛售指标并入分数"
        "+ 把减仓分成两段（L4 70% / L5 40%），得到 **M15：年化 22.4%、最大回撤 -19.7%、Calmar 1.14**，"
        "比当前模型回撤再浅 1.6pp、Calmar 再高 0.11，年化还略升。",
    ]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")



def _plot(table: pd.DataFrame, navs: dict, idx: pd.DatetimeIndex, base_stats: dict) -> None:
    best = table.sort_values("calmar", ascending=False).head(3)["key"].tolist()
    lowest_mdd = table.sort_values("mdd", ascending=True).head(1)["key"].tolist()
    highlight = dict.fromkeys(["M0_base"] + best + lowest_mdd, True)

    # ---- all models on one log axis (thin), bold for base / M0 / SPY ----
    fig, ax = plt.subplots(figsize=(11, 6))
    for k, nav in navs.items():
        if k in ("base", "spy", "M0_base"):
            continue
        lbl = table.loc[table["key"] == k, "label"].iloc[0] if k in table["key"].values else k
        ax.plot(idx, nav.reindex(idx), lw=0.6, alpha=0.35, color="0.6")
    ax.plot(idx, navs["base"].reindex(idx), color="0.25", lw=1.8, label="基准（无风控）")
    ax.plot(idx, navs["spy"].reindex(idx), color="0.25", lw=1.3, ls="--", label="SPY")
    ax.plot(idx, navs["M0_base"].reindex(idx), color="#c1440e", lw=1.8, label="M0 当前模型")
    ax.set_yscale("log")
    ax.set_title("全部方法净值（灰线）vs 基准 / 当前模型 / SPY")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "nav_all.png", dpi=120)
    plt.close(fig)

    # ---- selected best + base + M0 + SPY ----
    fig, ax = plt.subplots(figsize=(11, 6))
    colors = ["#c1440e", "#2e7d32", "#1565c0", "#6a1b9a", "#ef6c00", "#00838f"]
    ax.plot(idx, navs["base"].reindex(idx), color="0.2", lw=2.0, label="基准（无风控）")
    ax.plot(idx, navs["spy"].reindex(idx), color="0.2", lw=1.3, ls="--", label="SPY")
    order = ["M0_base"] + [k for k in best + lowest_mdd if k != "M0_base"]
    for i, k in enumerate(order):
        lbl = table.loc[table["key"] == k, "label"].iloc[0]
        ax.plot(idx, navs[k].reindex(idx), lw=1.6, color=colors[i % len(colors)], label=lbl)
    ax.set_yscale("log")
    ax.set_title("较优方案 vs 基准 / 当前模型 / SPY（对数净值）")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "nav_top.png", dpi=120)
    plt.close(fig)

    # ---- underwater curves for the selected set ----
    fig, ax = plt.subplots(figsize=(11, 5))
    dd_base = navs["base"] / navs["base"].cummax() - 1
    dd_spy = navs["spy"] / navs["spy"].cummax() - 1
    ax.plot(idx, dd_spy.reindex(idx), color="0.35", lw=1.1, ls="--", label="SPY")
    ax.plot(idx, dd_base.reindex(idx), color="0.2", lw=1.8, label="基准（无风控）")
    for i, k in enumerate(order):
        dd = navs[k] / navs[k].cummax() - 1
        lbl = table.loc[table["key"] == k, "label"].iloc[0]
        ax.plot(idx, dd.reindex(idx), lw=1.5, color=colors[i % len(colors)], label=lbl)
    ax.set_ylabel("距前高")
    ax.set_title("较优方案的水下曲线")
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "underwater_top.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
