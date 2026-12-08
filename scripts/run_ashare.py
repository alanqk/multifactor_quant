#!/usr/bin/env python
"""Run the A-share small-cap multi-factor strategy end to end (V2 rules)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ashare import data, engine, factors, performance, residual, screen, universe, weights
from ashare.fundamentals import Fundamentals
from ashare.schema import FALLBACK_WEIGHTS, N_STOCKS, PARAMS


def build_signals(md, months, univers, ind_panel, resid, fund, args) -> tuple[dict, dict]:
    formal_start = pd.Timestamp(args.signal_start)
    formal_idx = int(months.searchsorted(formal_start))
    warm_idx = max(0, formal_idx - 12)
    print(f"[ashare] {len(months)} month ends; warmup from {months[warm_idx].date()}, "
          f"formal from {months[formal_idx].date()}", file=sys.stderr)

    plan: dict[pd.Timestamp, engine.Plan] = {}
    rows, holdings, weight_rows, ic_rows = [], [], [], []
    history: dict[pd.Period, pd.Series] = {}
    prev = None
    prev_pos = None
    skipped = []

    for pos in range(warm_idx, len(months)):
        s = months[pos]
        t0 = time.time()
        raw = factors.compute(md, univers, resid, fund, s)
        s0 = factors.complete_sample(raw)
        scored = factors.scores(raw, s0)

        if prev is not None and prev_pos == pos - 1:
            ic = weights.monthly_ic(prev.cand_scores, prev.signal_date, s, md)
            history[weights.month_label(s)] = ic
            row = {"month": str(weights.month_label(s)), "signal_date": prev.signal_date.date()}
            row.update({k: float(v) for k, v in ic.items()})
            ic_rows.append(row)

        formal = pos >= formal_idx
        weight_row = None
        if formal:
            result = weights.weights_at(history, s)
            used, fallback = result.weights, result.fallback
            weight_row = {"month": str(weights.month_label(s)),
                          "objective": result.objective, "fallback": fallback}
            weight_row.update(used)
        else:
            used, fallback = dict(FALLBACK_WEIGHTS), True

        ind = ind_panel.loc[s]
        sel = screen.build(raw, s0, scored, ind, used, fallback)

        prev, prev_pos = sel, pos
        meta = {
            "signal_date": s.date(),
            "universe": sel.universe_size,
            "pool": sel.pool_size,
            "s0": sel.s0_size,
            "momentum_cut": sel.momentum_cut,
            "sync_cut": sel.sync_cut,
            "overlap": sel.overlap,
            "candidates": sel.candidate_size,
            "fallback": fallback,
            "formal": formal,
        }
        if not formal:
            rows.append(meta)
            continue

        exec_loc = int(md.calendar.get_loc(s)) + 1
        if exec_loc >= len(md.calendar):
            rows.append(meta)
            break

        if sel.candidate_size < N_STOCKS:
            skipped.append({"signal_date": str(s.date()), "candidates": sel.candidate_size})
            rows.append(meta)
            print(f"[ashare] {s.date()}: only {sel.candidate_size} candidates, skipping",
                  file=sys.stderr)
            continue

        exec_date = md.calendar[exec_loc]
        plan[exec_date] = engine.Plan(signal_date=s, names=sel.names)
        if weight_row is not None:
            weight_rows.append(weight_row)

        meta["exec_date"] = exec_date.date()
        meta["names"] = " ".join(sel.names)
        rows.append(meta)

        detail = pd.DataFrame({
            "rank": np.arange(1, len(sel.names) + 1),
            "code": sel.names,
        }).set_index("rank")
        detail["score"] = sel.score.reindex(sel.names).to_numpy()
        detail["s_score"] = sel.s_score.reindex(sel.names).to_numpy()
        for col in ("d_score", "v_score", "h_score", "l_score", "j_score"):
            detail[col] = sel.cand_scores[col].reindex(sel.names).to_numpy()
        detail["industry"] = ind.reindex(sel.names).to_numpy()
        detail["mc"] = raw.table.loc[sel.names, "mc"].to_numpy()
        detail.insert(0, "signal_date", s.date())
        holdings.append(detail)

        if pos % 12 == 0 or formal_idx == pos:
            print(f"[ashare] {s.date()} candidates={sel.candidate_size} "
                  f"names={len(sel.names)} fallback={fallback} "
                  f"({time.time() - t0:.1f}s)", file=sys.stderr)

    return plan, {
        "monthly": pd.DataFrame(rows),
        "holdings": pd.concat(holdings) if holdings else pd.DataFrame(),
        "weights": pd.DataFrame(weight_rows),
        "ic": pd.DataFrame(ic_rows),
        "skipped": skipped,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(data.DEFAULT_ROOT))
    ap.add_argument("--out", default="reports/ashare")
    ap.add_argument("--start", default="2014-01-02")
    ap.add_argument("--signal-start", default="2013-12-31")
    ap.add_argument("--end", default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.time()
    md = data.load(args.root, verbose=args.verbose)
    months = data.month_ends(md.calendar)
    if args.end is not None:
        months = months[months <= pd.Timestamp(args.end)]

    univers = universe.build(md.securities, md.total_mv, months)
    ind_panel = universe.build_industry(md.industry, months, univers.mc.columns)
    resid = residual.build(data.monthly_returns(md.returns), univers, ind_panel)
    fund = Fundamentals(md.financials, md.dividends)
    print(f"[ashare] inputs ready in {time.time() - t0:.1f}s", file=sys.stderr)

    plan, tables = build_signals(md, months, univers, ind_panel, resid, fund, args)
    if not plan:
        print("[ashare] no executable signal; check --signal-start and the calendar",
              file=sys.stderr)
        return 1

    first_exec = min(plan)
    end = args.end or md.calendar[-1]
    result = engine.run(md, plan, start=first_exec, end=end, params=PARAMS)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tables["monthly"].to_csv(out / "monthly.csv", index=False, encoding="utf-8-sig")
    tables["holdings"].to_csv(out / "holdings.csv", index=True, encoding="utf-8-sig")
    tables["weights"].to_csv(out / "weights.csv", index=False, encoding="utf-8-sig")
    tables["ic"].to_csv(out / "ic_history.csv", index=False, encoding="utf-8-sig")
    result.exposure.to_csv(out / "exposure.csv", index=False, encoding="utf-8-sig")
    for name, acc in (("full", result.full), ("risk", result.risk)):
        frame = pd.DataFrame({
            "nav": acc.nav, "ret": acc.ret, "stock_weight": acc.actual,
            "cash": acc.cash, "target": acc.target, "fee": acc.fee,
            "turnover": acc.turnover, "writeoff": acc.writeoff,
        })
        frame.to_csv(out / f"daily_{name}.csv", encoding="utf-8-sig")

    summary = {
        "rule_version": "V2 (2026-12-03)",
        "start": str(result.full.nav.index[0].date()),
        "end": str(result.full.nav.index[-1].date()),
        "full": performance.stats(result.full.ret),
        "risk": performance.stats(result.risk.ret),
        "exposure_months": int(len(result.exposure)),
        "mean_exposure": float(result.exposure["q_next"].mean()),
        "fallback_months": int(tables["monthly"]["fallback"].sum()),
        "skipped_months": tables["skipped"],
        "cost_one_way": PARAMS.cost_one_way,
        "target_vol": PARAMS.target_vol,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    _write_report(out / "summary.md", summary, result, tables)
    print(f"[ashare] done in {time.time() - t0:.1f}s -> {out}", file=sys.stderr)
    return 0


def _write_report(path: Path, summary: dict, result, tables) -> None:
    lines = [
        "# A 股小市值多因子策略 - 回测结果",
        "",
        f"- 规则版本：{summary['rule_version']}",
        f"- 区间：{summary['start']} ~ {summary['end']}",
        f"- 单边成本：{summary['cost_one_way']:.4f}",
        "",
        "## 绩效（日频、费后）",
        "",
        "| 账户 | 年化收益 | 年化波动 | 夏普 | 最大回撤 | Calmar |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name in ("full", "risk"):
        st = summary[name]
        lines.append(
            f"| {'同名单满仓' if name == 'full' else '实际风控'} "
            f"| {st['cagr']:.2%} | {st['vol']:.2%} | {st['sharpe']:.2f} "
            f"| {st['max_drawdown']:.2%} | {st['calmar']:.2f} |")
    lines += [
        "",
        f"- 月度目标仓位均值：{summary['mean_exposure']:.2%}",
        f"- 使用固定回退权重的月份：{summary['fallback_months']}",
        f"- 候选不足 20 家而停做的月份：{len(summary['skipped_months'])}",
        "",
        "月度明细见 `monthly.csv`、`holdings.csv`、`weights.csv`、`ic_history.csv`，"
        "日频净值见 `daily_full.csv` / `daily_risk.csv`。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
