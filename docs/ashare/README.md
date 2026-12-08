# A 股小市值多因子策略（V2，2026-12-03）

独立于 `src/mf/`（美股）的 A 股实现，规则来源为
`A股小市值多因子策略_独立复现指引_20261203.docx`。本目录只说明**输入数据契约、
数据获取方式、口径差异**；算法本身按第 2–13 节写在 `src/ashare/` 里。

## 1. 代码结构

| 模块 | 内容 |
|---|---|
| `src/ashare/schema.py` | 全部规则参数与输入列契约（唯一常量来源） |
| `src/ashare/data.py` | 读取 7 个输入、统一证券身份、宽表与日/月收益 |
| `src/ashare/universe.py` | 历史上市范围、市值排序、极小/小盘/大盘分组、申万行业区间 |
| `src/ashare/fundamentals.py` | 最早/最新版本选择、报告期锚点 q、SQ/TTM、12 项原始指标 |
| `src/ashare/factors.py` | 低波动、候选原始值、嵌套分位评分 |
| `src/ashare/residual.py` | MKT/SMB/留一行业收益、36 月 OLS 与残差动量 J |
| `src/ashare/screen.py` | S0、联合剔除、行业内规模分、前 20 名单 |
| `src/ashare/weights.py` | 月度秩 IC、12×5 矩阵、`linprog(highs)` 动态权重 |
| `src/ashare/engine.py` | 双账户逐日回放（费后净值、涨跌停/停牌/退市/10% 保护） |
| `src/ashare/performance.py` | 年化收益、夏普、波动、回撤、Calmar |
| `src/ashare/multimarket.py` | 与美股策略按权重合成并扫描 |

## 2. 快速开始

```bash
# 1) 把数据放到 data/ashare/（列名见第 3 节，parquet 或 csv 均可）
# 2) 跑 A 股策略
python scripts/run_ashare.py --root data/ashare --out reports/ashare

# 3) 与美股策略做权重扫描（默认用风控账户，换满仓账户加 --ashare .../daily_full.csv）
python scripts/run_multimarket.py \
  --ashare reports/ashare/daily_risk.csv \
  --us reports/crsp/equity_curve.csv \
  --out reports/multimarket
```

权重扫描是**全样本内**选择（0–100%，步长 5%，目标可选 `sharpe`/`calmar`/`cagr`），
不是滚动样本外结果；正式使用前应做滚动窗口验证。

没有 A 股数据时可以先跑合成数据的端到端自测：

```bash
python -m pytest tests/test_ashare_rules.py tests/test_ashare_pipeline.py
```

产物（`reports/ashare/`）：

- `monthly.csv`：每月历史上市数、小盘数、S0、两类剔除、重叠数、候选数、权重、名单
- `holdings.csv`：每月前 20 名的分数、五项因子分位、行业规模分、行业、市值
- `weights.csv` / `ic_history.csv`：5 项内部权重、目标函数值、12×5 IC 历史
- `exposure.csv`：满仓账户 60 日年化波动、取整前/后仓位
- `daily_full.csv` / `daily_risk.csv`：两账户逐日净值、股票占比、现金、费用、换手
- `summary.json` / `summary.md`：绩效汇总

## 3. 输入数据契约

所有文件放在 `--root` 下，同名 `.parquet` 优先于 `.csv`（CSV 用 UTF-8 BOM）。
金额单位必须**全表统一**（元或万元之一）：市值、资产、权益、收入、利润不可混用。

### 3.1 `calendar.csv`

| 列 | 说明 |
|---|---|
| `date` | 统一 A 股交易日序列，必须只含**已结束**的月份；最后一个月未走完时用 `--end` 截断 |

### 3.2 `daily.csv`（日行情，长表）

| 列 | 必填 | 说明 |
|---|---|---|
| `date`、`code` | 是 | `code` 为统一证券代码（字符串，带交易所后缀也可以） |
| `close` | 是 | 未复权收盘价 P |
| `preclose` | 是 | 当日记录里的未复权前收盘价，用于回退推算涨跌停 |
| `adj_factor` | 是 | 复权因子 F（正数）；收益 = P·F / 前一有效 P·F − 1 |
| `volume` | 是 | 成交量；`close>0 且 volume>0` 才算有效报价 |
| `limit_up` / `limit_down` | 否 | 当日涨跌停价；同日多条记录分别取最小/最大 |
| `status` | 否 | 交易状态码：2/3 禁买、5/6 禁卖；同日冲突或未知则回退推算 |

### 3.3 `market_cap.csv`

| 列 | 说明 |
|---|---|
| `date`、`code`、`total_mv` | 总市值；只取正值，缺失沿用此前最近一笔（不设过期天数） |

### 3.4 `securities.csv`（证券主档）

| 列 | 必填 | 说明 |
|---|---|---|
| `code` | 是 | 统一证券代码 |
| `list_date` | 是 | 上市日 |
| `delist_date` | 否 | 退市日；空表示仍在交易 |
| `board` | 否 | `main` / `gem` / `star` / `bse`；缺失时按代码前缀推断 |
| `is_b_share`、`is_cdr` | 否 | 1/0 或 true/false；B 股与 CDR 剔除 |

北交所仅在 `2021-11-15` 及以后计入历史上市范围。

### 3.5 `code_changes.csv`

| 列 | 说明 |
|---|---|
| `old_code`、`new_code`、`effective_date` | 代码变更链；行情/市值/财报/分红/行业全部按链统一到最终代码 |

同一证券同一日期同时存在新旧代码记录时，优先保留“原代码 = 统一代码”的那条，
否则按原代码升序取第一条（`data.unify_codes`）。

### 3.6 `industry.csv`（申万一级，区间表）

| 列 | 说明 |
|---|---|
| `code`、`sw_l1`、`in_date`、`out_date` | `in_date ≤ s` 且 `out_date` 为空或 `> s` 视为有效；同股票同期多个不同行业记为缺失 |

### 3.7 `financials.csv`（三大报表合并累计值，长表）

| 列 | 必填 | 说明 |
|---|---|---|
| `code`、`report_period`、`announce_date`、`version` | 是 | `report_period` 必须是 3/6/9/12 月自然季度末；`announce_date ≥ report_period` |
| `actual_announce_date` | 否 | 实际公告日；存在时披露日取 `max(announce_date, actual_announce_date)`，且实际公告日不得为空 |
| `freq` | 否 | `cumulative`/`ytd`/`累计` 之外的行被丢弃（不允许单季表混入） |
| `scope` | 否 | `consolidated`/`合并` 之外的行被丢弃（不允许母公司表混入） |
| `ni` | 是 | 归母净利润（年初至今累计） |
| `extra_item` | 是 | 非经常性损益合计（累计，税后归母口径；用于 AP = NI − EX） |
| `revenue` | 是 | 营业收入（累计） |
| `total_revenue` | 是 | 营业总收入（累计） |
| `cost` | 是 | 营业成本（累计） |
| `ocf` | 是 | 经营活动现金流量净额（累计） |
| `asset` | 是 | 期末总资产 |
| `equity` | 是 | 期末归母股东权益 |

同一 `(code, report_period, announce_date)` 有多条记录时：某字段只有在“全部记录都非空
且取值唯一”时才保留，否则记为缺失（最早版本与最新版本口径一致）。

### 3.8 `dividends.csv`

| 列 | 必填 | 说明 |
|---|---|---|
| `code`、`ex_date`、`announce_date`、`cash_total` | 是 | 除息日、实施公告日、税前现金分红总额 |
| `report_period` | 否 | 对应报告期，用于同一事件去重 |

规则：窗口 `(s − 1 年, s]`；无事件 → D = 0；有事件但金额或公告日缺失、公告日 > s、
或同事件现金条款冲突 → 该公司 D 记为缺失（不当作 0）。

## 4. 数据从哪里获取

> 下面以 Tushare Pro 为主方案（积分制，日频与财报齐全），AkShare / BaoStock 可免费
> 起步但财报公告日与历史行业较弱；Wind / Choice / CSMAR / JQData 口径最接近本文。
> **字段名请以供应商当前文档为准**，下表是语义映射，不是可直接复制的列名清单。

| 需要的数据 | Tushare Pro | 备选 | 落到哪个文件 |
|---|---|---|---|
| 交易日历 | `trade_cal`（SSE，`is_open=1`） | AkShare `tool_trade_date_hist_sina` | `calendar.csv` |
| 日行情 | `daily`（`close`、`pre_close`、`vol`） | AkShare `stock_zh_a_hist`；BaoStock `query_history_k_data_plus` | `daily.csv` |
| 复权因子 | `adj_factor` | JQData `get_price(fq='post')` 反推 | `daily.csv.adj_factor` |
| 涨跌停价 | `stk_limit`（`up_limit`、`down_limit`） | 由 `pre_close` 按板块比例推算 | `daily.csv.limit_up/down` |
| 停牌/交易状态 | `suspend_d`、`daily` 缺失行 | 当日无行情即视为不可交易 | `daily.csv.status`（可选） |
| 总市值 | `daily_basic.total_mv`（**万元**） | AkShare `stock_zh_a_spot_em`（仅最新） | `market_cap.csv` |
| 证券主档 | `stock_basic`（`list_date`、`delist_date`、`market`） | BaoStock `query_stock_basic` | `securities.csv` |
| 代码变更 | `namechange`（`start_date`） | 交易所公告整理 | `code_changes.csv` |
| 申万一级行业 | `index_classify` + `index_member_all`（`in_date`、`out_date`） | JQData `get_industry`；Wind `SWID` 历史 | `industry.csv` |
| 利润表 | `income`（`ann_date`、`f_ann_date`、`end_date`、`report_type`、`total_revenue`、`revenue`、`oper_cost`、`n_income_attr_p`） | Wind `AShareIncome`；CSMAR | `financials.csv` |
| 资产负债表 | `balancesheet`（`total_assets`、`total_hldr_eqy_exc_min_int`） | 同上 | `financials.csv` |
| 现金流量表 | `cashflow`（`n_cashflow_act`） | 同上 | `financials.csv` |
| 非经常性损益 | 财务报表附注「非经常性损益」表；Wind `nonrecurringgainloss`；JQData `non_recurring_gain_loss` | 若只有扣非净利润，可用 `EX = 归母净利润 − 扣非净利润` 反推（见第 6 节） | `financials.csv.extra_item` |
| 分红 | `dividend`（`ex_date`、`imp_ann_date`/`ann_date`、`cash_div_tax`、`base_share`） | Wind `AShareDividend` | `dividends.csv` |

单位提醒：

- Tushare `total_mv` 是**万元**，而三大报表是**元**；二者必须换算到同一单位，否则
  V1/V2/V3 与 D 会整体差 1e4 倍。
- 每股分红要乘基数股数得到 `cash_total`；多次分红按事件去重，不能重复累加。
- 复权因子用“后复权因子”或“前复权比例”都可以，只要同一证券全历史一致；收益由
  `P·F` 相邻两个有效报价计算。

规模与格式建议：

- 2005–2025 全 A 日行情约 2000 万–3000 万行，CSV 3–5 GB；`daily`/`market_cap` 建议存
  parquet（本包优先读 parquet），可把读取时间从分钟级降到十几秒。
- 财务表按 `(code, report_period, version)` 存全量版本；不要只留最后修订版，否则
  最早版本口径无法重建。

## 5. 已实现的规则要点

- 月份信号：`s` 收盘后定信号，`e`（下一交易日）收盘执行；`q` 锚点为 `s` 前已披露、
  报告期末不早于 `s−1 年` 的最早版本利润表季度。
- `SQ`/`TTM` 按季度转换；除分母要求正资产/正权益/正收入外不做绝对值处理。
- 剔除：`MOM` 末 `floor(n0/5)` 与 `BAD_sync` 取并集；`BAD_sync` 为“累计毛利率下降
  且归母 ROE 连续两个季度下降”。
- 评分：`V/Q/G` 先内部平均分位再外层分位，`H = P((Q+G)/2)`；`L`、`J` 缺失记 0.5。
- 权重：12×5 IC 缺失任一格 → 固定回退权重（0.2375×4 + 0.05）；否则 HiGHS 线性规划。
- 行业规模分只在剔除后的 C 内计算，组内不足 5 家或行业缺失记 0.5。
- 账户：满仓账户目标 100%，风控账户目标 `q_next/20`；`q_next` 由满仓账户 60 日费后
  年化波动按 `clip(0.15/σ, 0.2, 1)` 后取 10% 档（0.5 向上）得到。
- 成交：±0.0049 元涨跌停边界、状态码 2/3 与 5/6、10% 买入保护、2016-01-04/07 熔断、
  退市核销、单边 10bps、连续金额记账。

## 6. 已知口径差异与替代处理

按指引第 15 节要求，以下差异单独保留，不与基线结果混用：

1. **非经常性损益**：若数据源只给“扣非净利润”，本包按 `EX = NI − 扣非净利润` 反推，
   再走 `AP = NI − EX`。数学上等价于直接使用供应商扣非值，但失去了“从利润表科目重建”
   的独立性；属于供应商口径，需与附注口径分开比较。
2. **财报版本**：多数商业库只保留最新修订版，无法重建“最早披露版本”。若只能拿到
   单版本，本包会把该版本同时用于两类因子，这与规范的 PIT 口径存在系统差异。
3. **申万行业回溯**：供应商通常按当前分类回溯历史区间（`in_date/out_date`），“分类
   版本”本身不是逐期发布口径；本包按区间取当期唯一行业，冲突记缺失。
4. **公告日**：有 `announce_date` 不等于严格 PIT；若同时有实际公告日，取较晚者，
   并丢弃实际公告日为空的记录（`actual_announce_date` 列）。
5. **交易状态冲突**：同一证券同日多条不同状态时，本包在 `data.load` 里把它们合成为
   缺失（未知），从而走保守的 5%/10%/20%/30% 回退边界。
6. **退市回收**：账户按 0 回收核销；IC 研究标签按指引记 −1（`e < 退市日 ≤ T`）。
7. **名单不足 20 家**：该月不建仓、不补足，记入 `monthly.csv` 与 `summary.json` 的
   `skipped_months`；回测区间因此可能断裂，正式比较需说明。
8. **合成数据**：`tests/ashare_fixture.py` 只用于验证记账与时点逻辑，不代表真实收益。

## 7. 性能

以 2014–2025、约 5000 只证券估算：行情加载与宽表约 1–3 分钟（取决于 CSV/parquet）、
残差面板 2–5 分钟、每月信号约 0.2–0.5 秒、逐日双账户回放 10–30 秒。全流程在普通
笔记本上约 5–10 分钟。
