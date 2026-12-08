#!/usr/bin/env python
"""Scan A-share / US sleeve weights and report the blended performance."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ashare import multimarket
from ashare.performance import annual_returns, stats

OBJECTIVES = ("sharpe", "calmar", "cagr")


def load_ashare(path: Path, column: str = "ret") -> pd.Series:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df.iloc[:, 0])
    return df.set_index("date")[column].astype(float)


def load_us(path: Path, column: str = "strategy_ret") -> pd.Series:
    df = pd.read_csv(path)
    df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")[column].astype(float)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ashare", default="reports/ashare/daily_risk.csv")
    ap.add_argument("--us", default="reports/crsp/equity_curve.csv")
    ap.add_argument("--out", default="reports/multimarket")
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--objective", default="sharpe", choices=OBJECTIVES)
    args = ap.parse_args(argv)

    a = load_ashare(Path(args.ashare))
    u = load_us(Path(args.us))
    frame = multimarket.align(a, u)
    table = multimarket.scan(frame, args.step)
    pick = multimarket.best(table, args.objective)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "weight_scan.csv", index=False, encoding="utf-8-sig")

    w = float(pick["w_ashare"])
    series = multimarket.combine(frame, w)
    nav = (1.0 + series).cumprod()
    pd.DataFrame({"date": frame.index, "nav": nav.to_numpy(),
                  "ret": series.to_numpy()}).to_csv(out / "best_nav.csv", index=False,
                                                    encoding="utf-8-sig")

    payload = {
        "objective": args.objective,
        "best": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                 for k, v in pick.items()},
        "correlation": multimarket.correlation(frame),
        "samples": int(len(frame)),
        "start": str(frame.index[0].date()),
        "end": str(frame.index[-1].date()),
        "ashare_only": stats(frame["ashare"]),
        "us_only": stats(frame["us"]),
        "blend": stats(series),
        "annual_returns": {str(k): float(v) for k, v in annual_returns(series).items()},
    }
    (out / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    _report(out / "summary.md", payload, table)
    print(f"[multimarket] best w_ashare={w:.2f} -> {out}", file=sys.stderr)
    return 0


def _report(path: Path, payload: dict, table: pd.DataFrame) -> None:
    b = payload["best"]
    lines = [
        "# 美股 + A 股多因子组合权重扫描",
        "",
        f"- 区间：{payload['start']} ~ {payload['end']}（{payload['samples']} 个交易日）",
        f"- 两策略日收益相关系数：{payload['correlation']:.3f}",
        f"- 优化目标：{payload['objective']}",
        "",
        "## 最优权重",
        "",
        f"- A 股小市值：{b['w_ashare']:.0%}，美股多因子：{b['w_us']:.0%}",
        f"- 年化收益 {b['cagr']:.2%}，年化波动 {b['vol']:.2%}，"
        f"夏普 {b['sharpe']:.2f}，最大回撤 {b['max_drawdown']:.2%}，"
        f"Calmar {b['calmar']:.2f}",
        "",
        "## 单策略与组合对比",
        "",
        "| 组合 | A 股权重 | 年化收益 | 年化波动 | 夏普 | 最大回撤 | Calmar |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    rows = [
        ("A 股小市值（风控账户）", 1.0, payload["ashare_only"]),
        ("美股多因子", 0.0, payload["us_only"]),
        ("最优混合", b["w_ashare"], payload["blend"]),
    ]
    for name, w, st in rows:
        lines.append(
            f"| {name} | {w:.0%} | {st['cagr']:.2%} | {st['vol']:.2%} "
            f"| {st['sharpe']:.2f} | {st['max_drawdown']:.2%} | {st['calmar']:.2f} |")
    lines += ["", "注：权重在全部样本内选择，未做滚动样本外验证；完整扫描见 `weight_scan.csv`。", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
