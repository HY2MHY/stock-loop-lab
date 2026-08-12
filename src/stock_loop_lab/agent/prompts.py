"""Bilingual prompt templates. System prompts in Chinese; JSON schemas in English.

``spec_json()`` renders the schema from PARAM_SPECS so validation and prompts
never drift.
"""

from __future__ import annotations

import json

from stock_loop_lab.agent.validation import CROSS_PARAM_CONSTRAINTS, PARAM_SPECS


def spec_json() -> str:
    """Render PARAM_SPECS + cross-constraints as a compact JSON schema block."""
    schema: dict = {}
    for sname, params in PARAM_SPECS.items():
        schema[sname] = {
            pname: {
                "type": "int" if spec.type is int else "float",
                "min": spec.min,
                "max": spec.max,
            }
            for pname, spec in params.items()
        }
    cross_text = {
        "sma_crossover": "fast_window must be < slow_window",
        "rsi_mean_reversion": "exit_level must be > oversold",
        "rsi_sma_stop": "exit_level must be > oversold",
    }
    schema["_constraints"] = cross_text
    return json.dumps(schema, ensure_ascii=False, indent=1)


def nl_strategy_prompts(description: str, spec: str, errors: str = "") -> tuple[str, str]:
    system = f"""你是一名量化策略研究员。用户会用自然语言描述一个交易策略想法（中文或英文）。
你必须把想法映射到【现有策略族】之一，并为每个参数给出数值。
可用的策略族与参数约束（只能使用这些，禁止编造新策略或新参数）:
{spec}

输出严格的 JSON（不要 markdown 代码块，不要解释）:
{{"strategy": "<snake_case 策略名>", "params": {{"<参数名>": <数值>}}, "rationale": "<一两句中文说明>"}}"""
    user = f"策略想法：{description}\n\n"
    if errors:
        user += f"上次输出有误，请修正后重试。错误：{errors}\n\n"
    user += "只输出 JSON。"
    return system, user


def agentic_search_prompts(history_text: str, spec: str, k: int) -> tuple[str, str]:
    system = f"""你是一个量化研究团队的"搜索策略"智能体。系统正在做 train/test 切分的回测循环，
目标是提高测试集 Sharpe、控制最大回撤、避免过拟合。
你只能从【现有策略族】中挑选参数组合，数量恰好 {k} 个。
不要重复历史中已经测试过的 (策略, 参数) 组合；优先探索与当前最优相近但未试过的参数，
以及历史表现好的策略族。参数必须满足约束：
{spec}

输出严格的 JSON（不要 markdown 代码块）:
{{"proposals": [
  {{"strategy": "sma_crossover", "params": {{"fast_window": 10, "slow_window": 40}}, "rationale": "..."}},
  ...
]}}"""
    user = f"最近的回测历史（旧→新）：\n{history_text}\n\n只输出 JSON。"
    return system, user


def critique_prompts(iteration_summary: str) -> tuple[str, str]:
    system = (
        "你是一名量化风控研究员。请对下面这次回测给出 2-4 句中文批评性点评："
        "指出过拟合风险、参数敏感性、市场状态依赖、与基准的差异。不要重复数据本身。"
    )
    return system, iteration_summary


def report_insights_prompts(loop_summary: str, top_candidates: str, benchmark: str) -> tuple[str, str]:
    system = (
        "你是一名量化研究主编。请根据研究循环的结果撰写一段中文研究洞察，"
        "3-5 条 markdown 无序列表：整体结论、最佳候选的可信度与风险、与基准的对比、"
        "下一步最值得做的实验。不要编造数据。不要输出任何标题，直接输出列表内容。"
    )
    user = f"循环概要：\n{loop_summary}\n\n最优候选：\n{top_candidates}\n\n基准（买入持有）：\n{benchmark}"
    return system, user
