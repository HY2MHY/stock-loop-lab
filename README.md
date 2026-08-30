# Stock Loop Lab｜约束型 Agent 回测研究闭环

> 将自然语言研究目标转化为可验证的策略参数，在明确的策略白名单和风险边界内完成回测、校验、复盘与报告。

[English](README.en.md) · [项目案例](docs/CASE_STUDY.zh-CN.md) · [架构](docs/ARCHITECTURE.md) · [评测](docs/EVALUATION.md) · [失败分析](docs/FAILURE_ANALYSIS.md)

**状态：** 个人项目 / 本地研究原型（prototype）<br>
**职责：** 独立完成回测引擎、Agent 参数搜索、校验与降级、CLI、报告和测试<br>
**边界：** 不连接券商、不执行交易、不生成或运行任意代码，不构成投资建议

## 快速了解

- **完整研究闭环：** `PLAN → RUN → VALIDATE → CRITIQUE → ADJUST → REPORT`
- **9 种内置策略：** Buy & Hold、SMA/EMA 趋势、RSI 均值回归、动量、成交量确认、波动率过滤等
- **14 项绩效与风险指标：** 包括 CAGR、Sharpe、Sortino、Calmar、最大回撤、换手率和交易次数
- **回测约束：** 日频、只做多、信号延后一日执行，并纳入交易成本与滑点
- **Agent 安全边界：** 只能选择策略注册表中的名称和类型化参数；无效或重复提案被拒绝，失败时确定性回退到网格搜索
- **可复现验证：** 当前测试套件包含 160 项自动化测试，覆盖指标、策略、回测、Agent 校验、搜索、降级和报告

## 为什么需要 Agent

普通网格搜索稳定、可复现，但不能理解“希望降低回撤，同时保留趋势收益”这类自然语言目标。Stock Loop Lab 让 LLM 负责解释目标和提出候选参数，所有候选仍必须经过确定性验证：

```text
研究目标
   ↓
LLM 提议策略名称与参数
   ↓
策略白名单 → 类型校验 → 范围校验 → 跨参数约束 → 重复提案检查
   ↓                         失败
回测与训练/测试验证 ←──────── 网格搜索降级
   ↓
JSONL 研究日志 + Markdown 报告 + CSV 指标 + 曲线图
```

LLM 不接触交易账户，也不能生成 Python 代码。即使模型不可用或返回错误 JSON，研究流程仍可通过确定性网格继续运行。

## 快速开始

```bash
git clone https://github.com/HY2MHY/stock-loop-lab.git
cd stock-loop-lab
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

运行确定性研究循环：

```bash
stock-loop run --config configs/example.yaml
```

运行 Agent 参数搜索：

```bash
# 本地 Ollama，或按 .env.example 配置 Anthropic-compatible endpoint
stock-loop run --config configs/agent.yaml
```

从自然语言生成受约束策略：

```bash
stock-loop nl-strategy "RSI 均值回归，14 日窗口，超卖 30 买入，回到 55 卖出" --config configs/agent.yaml
```

运行测试：

```bash
pytest -q
```

## 输出

| 文件 | 用途 |
|---|---|
| `summary.md` | 研究过程、候选结果与限制说明 |
| `results.csv` | 每次迭代的指标和验收结果 |
| `loop_journal.jsonl` | 可追加、可追溯的研究日志 |
| `equity_curve_*.png` | 权益曲线 |
| `drawdown_*.png` | 回撤曲线 |

生成文件默认位于 `outputs/`，已被 `.gitignore` 排除，避免将本地研究数据和大文件提交到仓库。

## 数据与配置

- 默认通过 `yfinance` 下载公开历史行情，也支持本地 CSV。
- Agent 可使用本地 Ollama 或 Anthropic-compatible endpoint；环境变量模板见 [.env.example](.env.example)。
- API token、生成报告、缓存和本地行情文件不进入版本库。

## 当前限制

- 仅支持日频、只做多策略，不支持做空、杠杆、期权或盘中执行。
- 训练/测试切分降低了直接过拟合风险，但不能消除幸存者偏差、参数挖掘偏差或市场结构变化。
- 回测结果只说明历史数据上的模拟表现，不代表未来收益。
- 当前没有券商执行、实时风控、多用户权限或线上服务。

## 免责声明

本项目仅用于软件工程、Agent 约束设计和量化研究方法验证，不构成投资建议。历史回测表现不代表未来结果。
