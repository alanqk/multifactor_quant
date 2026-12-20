# 美股多因子量化研究系统（Multifactor）

面向研究的长线多因子框架：动量 / 低波动 / 价值 / 质量，月度再平衡，带默认风控。数据默认使用 Sharadar 免费 DJIA 30 样本（`test-api-key`）。

## 快速开始

```bash
git clone https://github.com/alanqk/multifactor_quant.git
cd multifactor_quant
python -m venv .venv && source .venv/bin/activate
pip install -e .
# data/raw/ 已含免费 DJIA-30 样本 SEP.csv / SF1.csv / TICKERS.csv，可直接回测
python scripts/run_backtest.py               # 因子 + 回测 + reports/
# 需要刷新样本时再运行：python scripts/download_sharadar_sample.py
```

报告输出：

- `reports/summary.md` — 中文摘要与 caveats
- `reports/equity_curve.csv` / `equity_curve.png`
- `reports/stats.json`
- `data/processed/*.parquet` — 因子面板

## 目录结构

```
multifactor_quant/
  config/default.yaml          # 宇宙、回看、再平衡、成本、风控
  src/mf/
    data/                      # Sharadar 下载与 PIT 对齐
    factors/                   # momentum / low_vol / value / quality / combine
    portfolio/                 # 分数 → 权重
    risk/                      # 流动性过滤、仓位约束、回撤熔断、L1-L6 日频叠加
    backtest/                  # 向量化月度引擎
  scripts/download_sharadar_sample.py
  scripts/run_backtest.py
  scripts/export_dashboard_data.py
  data/raw/                    # 已入库：SEP.csv SF1.csv TICKERS.csv
  reports/
  web/                         # GitHub Pages 静态看板（index.html）
  .github/workflows/pages.yml
  .github/workflows/run-backtest.yml
```

## 因子定义

| 因子 | 构建 | 排序方向 |
|------|------|----------|
| 动量 | 经典 12-1：过去 252 日收益剔除最近 21 日 | 高收益更好 |
| 低波动 | 250 日波动率；剔除僵尸股（250 日零收益占比 > 50%）；行业中性 | 低波动更好 |
| 价值 | E/P、B/P、S/P、EBITDA/EV 截面分位等权；用 SF1 `date` 做 PIT asof | 便宜更好 |
| 质量 | 简化 QMJ：GP/Assets、其 5 年 CAGR（样本不足回退 3 年）、利息保障倍数 | 高更好 |
| 合成 | 四分位等权平均（可在 yaml 改权重） | — |

可选增强（未默认开启，见配置注释）：基本面动量、小盘倾斜。

## 风控默认（已实现）

1. **准入过滤**：股价 ≥ $5；20 日美元成交额 ≥ $1M；至少 252 个交易日历史。
2. **僵尸股**：在低波因子内剔除（零收益占比过高）。
3. **持仓约束**：多头取综合分前 30%；等权；单票上限 10%；行业上限 35%。
4. **成本**：单边 10 bps（佣金 + 冲击近似），按再平衡换手扣除。
5. **回撤熔断**：净值相对峰值回撤 ≤ -20% 时空仓，回到新高后恢复。
6. **波动目标**：配置项存在，DJIA 样本默认关闭（票池过窄，杠杆意义不大）。

## 风控叠加：L1–L6 仓位上限（日频）

`src/mf/risk/overlay.py` 把市场危险度映射成六个档位。**L1–L4 只提示风险、不减仓；L5 减仓到四成；L6 清仓**：

| 档位 | 进入分数 | 仓位上限 | 含义 |
| --- | --- | --- | --- |
| L1 | — | 100% | 正常 |
| L2 | ≥0.30 | 100% | 谨慎：停止加仓 |
| L3 | ≥0.45 | 100% | 警惕：准备减仓清单 |
| L4 | ≥0.55 | 100% | 高风险：只减不加，等 L5 |
| L5 | ≥0.60 | 40% | 减到四成 |
| L6 | ≥0.90 + 确认 | 0% | 清仓 |

- 分数是六个 0–1 分量的加权平均：20 日波动分位 0.28、VIX 0.21、趋势 0.15、广度 0.14、波动尖峰 0.13、距顶回撤 0.09。部门相关性与非流动性测过、不进模型（相关性只当 L6 的确认输入）。
- **减仓当日生效，加仓要确认**：加仓需要分数掉到进入阈值以下 0.12、并连续 3 个交易日成立，一次只加一档。对称规则在 2018Q4/2022 会让档位来回抖 8/14 次，改完降到 3/11 次。
- **只有 L6 有确认门**：市场距顶 ≤-25% 且（VIX ≥45 或部门平均相关 ≥0.85）。减仓可逆、清仓不可逆，所以确认只留给清仓；给 L5 加确认会把首次减仓从 -5% 推迟到 -18%，Calmar 从 1.015 掉到 0.880。
- L5 的阈值是 0.60 而不是危机级的 0.75：L1–L4 不许减仓，L5 就必须承担「提前」，否则 2018Q4 / 2022 / 2025 三次回撤一次都不会有动作。
- **再入场下限**：市场距顶 >15%、5 日反弹 ≥3%、站上 10 日均线时仓位至少回到 80%，对付「确认型规则在底部必然滞后」。
- 回测基准是**三因子并集（每因子前 10）市值加权**组合（`reports/long30_union/holdings_3F_union_cap.csv` 的月末持仓 + CRSP 日收益）。日频口径：最大回撤 **-36.4% → -21.3%**、Sharpe 1.05 → 1.15、Calmar 0.67 → 1.02、年化 24.5% → 21.7%，一年只调 3.4 次仓。月末口径：-22.0% → -17.9%（已发布成绩单的 -22.05% 是月末口径，日频是 -36.4%，同一个组合，口径不同）。
- 基准与风控后都是**税前毛收益**：成绩单扣了 10bp × 单边换手（约 2.5bp/月），所以它的 24.04% 比这里的 24.47% 低 0.37pp，另 0.06pp 是年化分母。逐月相关 0.999999，加回成本后 1.0000——同一个组合。
- 图上还有第三条 **SPY** 曲线：用同一份 CRSP 日频面板里的 SPY（permno 84398，含股息总收益）重建，与组合同频同收盘口径，年化 14.8%、日频回撤 -33.7%。已发布成绩单里的 SPY 行是另一条偏价格性质的序列（年化 12.85%、Sharpe 0.742），两者不可混读，「相对SPY」以成绩单为准。

```bash
python scripts/run_risk_overlay.py            # 写 reports/risk_overlay/，约 30 秒
python scripts/run_risk_overlay.py --stress   # 追加 drop-one / 安慰剂 / 参数扰动
```

产物：`reports/risk_overlay/daily.csv`（逐日分数、档位、仓位、三条净值）、`stats.json`、`summary.md`（全样本表、月末/日频两套口径、四个回撤点含 SPY 对照、领先时间、稳健性）、`equity_drawdown.png`（三联：三条对数净值 / 水下曲线 / 仓位，四次大跌用红底标出，并在窗口内标注「无风控 → 风控」的回撤深度）。完整推导、与「L1–L4 也减仓」政策的代价对比、以及局限见 `docs/2026-12-12_风控模型方案.md`；近期更新与问答归档见 `docs/2026-12-17_风控更新与问答记录.md`。

优化实验（17 个方案，同基准 / 同成本 / 同段样本）：`python scripts/run_risk_experiments.py`，结果与图在 `reports/risk_overlay/experiments/`（`summary.md`、`nav_all.png`、`nav_top.png`、`underwater_top.png`）；其中「恐慌抛售占比 + 两段减仓」把回撤从 -21.3% 压到 -19.7%、Calmar 从 1.02 升到 1.14，但尚属样本内候选、未接入生产模块。

扩展指标与候选验证（2026-12-18 ~ 20）：`scripts/download_market_extras.py` / `scripts/download_fred.py` / `scripts/download_alt_data.py` 下载 Cboe、财政部、FRED、OFR、EPU、GPR、CFTC、FINRA 等公开数据到 `data/market/`；`scripts/risk_research/exp_*.py` 测试了 53 个扩展指标并检验候选——宏观/信用/流动性/情绪类均无稳定增量，只有涨跌线 `adv_dec` 有效（M0+涨跌线 0.15：Calmar 1.146；涨跌线+两段减仓：1.162），二者通过 2022–2025 检验段、20/30bp 成本、去单一事件与参数/口径邻域，M15 在 2022–2025 检验段不通过；候选尚待安慰剂与块状 bootstrap，**生产仍为 M0**。记录见 `docs/2026-12-20_风控指标扩展与验证记录.md`。

与看板里的「市场风险档位」不是同一个东西：看板那一栏由 `src/mf/regime.py` 用 30 只样本股等权指数算出，只做展示；这里的叠加用 1200 只股票的市值加权代理指数 + 广度 + 部门相关性，会真的乘到仓位上。

## 数据说明

- 免费 DJIA-30 样本 CSV 已放在 `data/raw/`（`SEP.csv`、`SF1.csv`、`TICKERS.csv`），克隆后可直接回测。需要刷新时运行 `python scripts/download_sharadar_sample.py`。
- 免费密钥 `test-api-key` **不能** bulk `years=5`（401），脚本改为按 DJIA 30 逐票 REST 拉取。
- 覆盖约最近 5 年；**无退市股**（样本本身是现任 DJIA 成分），存在幸存者偏差。
- 价值/质量使用 ART（as-reported TTM）+ `date` 字段 asof，避免用 `calendardate` 造成前视。
- 质量 5 年 CAGR 在样本上历史偏短，自动回退到 ≥3 年窗口。

付费后可把 `config/default.yaml` 的 `api_key` 换成正式密钥，并扩展 `sample_tickers` / 改用 bulk 下载全市场。

## 配置入口

编辑 `config/default.yaml`：宇宙过滤、因子回看、再平衡（`M`）、成本、单票/行业上限、回撤阈值等。

## 注意

本仓库用于研究与教学回测，不是实盘下单系统。实盘需接入券商、执行、实时风控与更完整的数据（含退市与 point-in-time 公告）。


## 看板源码

- `dashboard/multifactor_dashboard.canvas.tsx` — Cursor / Grok Bot Page 源码（`grok/canvas`，不在浏览器里运行）
- `dashboard/dash_data.json` — 看板数据快照（绩效、净值、持仓、因子排序）
- `reports/` — 最近一次样本回测摘要（`summary.md`、`stats.json`、`equity_curve.csv`）

免费 DJIA-30 样本已入库于 `data/raw/`。刷新数据用 `python scripts/download_sharadar_sample.py`，然后 `python scripts/run_backtest.py`。

## Web 看板 (GitHub Pages)

静态站点在 `web/`，入口是 `web/index.html`。页面用相对路径读取 `web/data/dash_data.json`，因此在项目 Pages 子路径 `/multifactor_quant/` 下也能打开。部署后的地址：

https://alanqk.github.io/multifactor_quant/

合并到 `main` 后，`.github/workflows/pages.yml` 会在 push（以及手动 `workflow_dispatch`）时把 `web/` 发布到 GitHub Pages。若站点还没打开过，需要在仓库里启用一次：

**Settings → Pages → Build and deployment → Source = GitHub Actions**

然后打开上面的 URL。

本地预览不需要构建，在仓库根目录执行：

```bash
python -m http.server -d web 8080
```

浏览器访问 http://127.0.0.1:8080/ 。直接用 `file://` 打开时，浏览器会拦截对 JSON 的读取。

改动 `web/app.js` 或 `web/styles.css` 后，要同时改 `web/index.html` 里对应的 `?v=` 版本号。`python -m http.server` 只发 `Last-Modified`、不发 `Cache-Control`，浏览器会按启发式缓存旧脚本，普通刷新未必拉得到新文件。

持仓表和因子排序里点击代码，会打开个股面板：公司名（`dash_data.json` 的 `tickers`）、该调仓日的价格 / 权重 / 因子排名，以及 TradingView 行情图。切换代码会拆掉旧图表再创建，避免残留多个 iframe。行情图要访问 `s3.tradingview.com`；脚本 6 秒内没加载成功会收起图表框并给出原因和外部链接，再点一次代码即可重试。图表脚本用的是 `tickers` 里的 `sym`（如 `ABT`），不是内部的 permno。

净值曲线下面有「组合风险」：最大回撤与当前回撤、年化波动和下行波动、Sharpe / Sortino / Calmar、日胜率与月胜率、盈亏比、赔率、平均换手，以及随调仓日变化的前 5 / 前 10 权重。单票超过 `max_name_weight` 时会标出。回撤曲线用日净值的滚动峰值，图上取月末。这些数字来自同一次样本回测，写在 `dash_data.json` 的 `risk` 和 `drawdown` 里。

「市场风险档位」是全市场状态，不是个股打分。代理指数是样本里 30 只股票的等权 `closeadj`。VIX 用已入库的 `data/market/VIX.csv`（CBOE 日收盘，CI 不联网下载）；文件缺失时，这一项改用代理指数的 5 日 / 60 日实现波动比。权重写在 `src/mf/regime.py`：回撤 0.28、20 日波动分位 0.18、VIX 0.18、50/200 日趋势 0.14、RSI(14) 0.08、乖离度 0.08、样本广度 0.06。RSI 超卖才明显加压力，超买只算轻度谨慎，而且权重只有 0.08，单靠 RSI 或乖离度到不了 L5/L6。升档要连续 2 个交易日，降档还要分数退出 0.06。每档的 `exposure_cap`（L1=1.00，L2=0.90，L3=0.75，L4=0.55，L5=0.25，L6=0）留给以后缩放目标仓位，这次不改回测净值。刷新 VIX 文件用 `python scripts/download_vix.py`。

## 在网页上执行回测

Pages 上的看板是静态页，浏览器不能跑 Python。页眉 **执行回测** 会说明这一点，并在新标签页打开工作流 [Run backtest](https://github.com/alanqk/multifactor_quant/actions/workflows/run-backtest.yml)（`.github/workflows/run-backtest.yml`）。在该页选择分支 `main`，再点 **Run workflow**。

工作流会：

1. 安装本包，用仓库里的 `data/raw/` CSV 运行 `python scripts/run_backtest.py`
2. 用回测结果重写完整快照（净值、绩效、持仓、因子排序、公司名与交易所），再运行 `python scripts/export_dashboard_data.py`，同时更新 `dashboard/dash_data.json` 和 `web/data/dash_data.json`
3. 只把 `reports/summary.md`、`reports/stats.json`、`reports/equity_curve.csv` 和这两份 JSON 提交回 `main`（不提交密钥或 `.env`）
4. 把 `web/` 部署到 GitHub Pages。用默认 `GITHUB_TOKEN` 推送到 `main` 不会再次触发 `pages.yml`，所以工作流在提交之后直接部署

本地同样两步：

```bash
python scripts/run_backtest.py
python scripts/export_dashboard_data.py
```

`run_backtest.py` 在写出 `reports/` 的同时生成完整 `dash_data.json`。`reports/equity_curve.csv` 本身没有持仓和因子排序，不能单独还原看板；导出脚本只做校验，并从 `TICKERS.csv` 补上公司名和交易所。跑完 Actions 后刷新网页即可。

仓库：[alanqk/multifactor_quant](https://github.com/alanqk/multifactor_quant)
