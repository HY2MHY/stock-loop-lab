"""Report generation: Markdown, CSV, JSONL, plots."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import pandas as pd

from stock_loop_lab.agent.provider import LLMError, LLMProvider, complete_with_retry
from stock_loop_lab.config import AppConfig
from stock_loop_lab.loop_engine import LoopState
from stock_loop_lab.metrics import Metrics, metrics_to_dict

DISCLAIMER = (
    "*For research and education only. Not financial advice. "
    "Past performance does not guarantee future results.*"
)


def _ai_insights_section(
    state: LoopState,
    config: AppConfig,
    provider: Optional[LLMProvider],
) -> str:
    """Generate the 'AI Research Insights' markdown section from the loop state.

    Returns "" when no provider is given, the feature is off, or the LLM call
    fails — the report then stays byte-identical to the static version.
    """
    if provider is None or not (config.agent.enabled and config.agent.enable_report):
        return ""

    accepted = [it for it in state.iterations if it.accepted]
    sorted_accepted = sorted(
        accepted,
        key=lambda x: x.test_metrics.sharpe_ratio if x.test_metrics else -999,
        reverse=True,
    )
    top_n = min(config.loop.top_n_reports, len(sorted_accepted))

    loop_summary_lines = [
        f"Total iterations: {state.total_iterations}",
        f"Accepted: {len(accepted)}",
        f"Rejected: {len(state.iterations) - len(accepted)}",
        f"Tickers: {', '.join(config.data.tickers)}",
        f"Date range: {config.data.start_date} to {config.data.end_date or 'today'}",
    ]
    top_lines = [
        (
            f"- {it.ticker} / {it.strategy_name} {it.parameters}: "
            f"test_sharpe={it.test_metrics.sharpe_ratio:.4f}, "
            f"test_cagr={it.test_metrics.cagr:.4%}, "
            f"test_maxdd={it.test_metrics.max_drawdown:.4%}"
        )
        for it in sorted_accepted[:top_n]
    ] or ["- (none passed validation)"]
    bench_lines = [
        f"- {it.ticker}: cagr={it.test_metrics.cagr:.4%}, "
        f"sharpe={it.test_metrics.sharpe_ratio:.4f}"
        for it in state.iterations
        if it.strategy_name == "buy_and_hold" and it.test_metrics
    ] or ["- (no benchmark iterations)"]

    from stock_loop_lab.agent.prompts import report_insights_prompts

    sys_p, usr_p = report_insights_prompts(
        loop_summary="\n".join(loop_summary_lines),
        top_candidates="\n".join(top_lines),
        benchmark="\n".join(bench_lines),
    )
    try:
        text = complete_with_retry(provider, sys_p, usr_p).strip()
    except LLMError:
        return ""  # degraded-but-safe: omit the section, keep the report valid
    if not text:
        return ""
    return "## AI Research Insights\n\n" + text + "\n"


def generate_summary_md(
    state: LoopState,
    config: AppConfig,
    output_path: str | Path = "outputs/summary.md",
    provider: Optional[LLMProvider] = None,
) -> str:
    """Generate a Markdown research report from the loop state.

    Optionally includes an AI-written 'AI Research Insights' section when a
    provider is given and ``config.agent.enable_report`` is set.

    Returns the path to the generated file.
    """
    op = Path(output_path)
    op.parent.mkdir(parents=True, exist_ok=True)

    accepted = [it for it in state.iterations if it.accepted]
    rejected = [it for it in state.iterations if not it.accepted and it.errors == []]
    errored = [it for it in state.iterations if it.errors]

    lines: list[str] = []

    lines.append("# Stock Loop Lab — Research Report")
    lines.append("")
    lines.append(DISCLAIMER)
    lines.append("")

    # Config summary
    lines.append("## Configuration Summary")
    lines.append("")
    lines.append(f"- **Project**: {config.project.name}")
    lines.append(f"- **Tickers**: {', '.join(config.data.tickers)}")
    lines.append(f"- **Date Range**: {config.data.start_date} to {config.data.end_date or 'today'}")
    lines.append(f"- **Train Ratio**: {config.validation.train_ratio}")
    lines.append(f"- **Initial Capital**: ${config.backtest.initial_capital:,.0f}")
    lines.append(f"- **Transaction Cost**: {config.backtest.transaction_cost_bps} bps")
    lines.append(f"- **Slippage**: {config.backtest.slippage_bps} bps")
    lines.append(f"- **Risk-Free Rate**: {config.backtest.risk_free_rate}")
    lines.append(f"- **Max Iterations**: {config.loop.max_iterations}")
    lines.append(f"- **Patience**: {config.loop.patience}")
    lines.append(f"- **Validation Rules**: sharpe >= {config.validation.min_test_sharpe}, "
                 f"drawdown >= {config.validation.max_drawdown_limit}, "
                 f"min_trades >= {config.validation.min_trades}, "
                 f"positive_cagr = {config.validation.require_positive_test_cagr}")
    lines.append("")

    # Summary
    lines.append("## Loop Summary")
    lines.append("")
    lines.append(f"- **Total Iterations**: {state.total_iterations}")
    lines.append(f"- **Accepted**: {len(accepted)}")
    lines.append(f"- **Rejected**: {len(rejected)}")
    lines.append(f"- **Errored**: {len(errored)}")
    if state.best_candidate:
        best = state.best_candidate
        lines.append(f"- **Best Candidate**: `{best.ticker}` / `{best.strategy_name}` / {best.parameters}")
        if best.test_metrics:
            tm = best.test_metrics
            lines.append(f"  - Test Sharpe: {tm.sharpe_ratio:.4f}")
            lines.append(f"  - Test CAGR: {tm.cagr:.4%}")
            lines.append(f"  - Test Max Drawdown: {tm.max_drawdown:.4%}")
    lines.append("")

    # Accepted candidates
    lines.append("## Top Accepted Candidates")
    lines.append("")
    if accepted:
        # Sort by test sharpe desc
        sorted_accepted = sorted(
            accepted,
            key=lambda x: x.test_metrics.sharpe_ratio if x.test_metrics else -999,
            reverse=True,
        )
        lines.append("| # | Ticker | Strategy | Parameters | Test Sharpe | Test CAGR | Test MaxDD | Trades |")
        lines.append("|---|--------|----------|------------|-------------|-----------|------------|--------|")
        for rank, it in enumerate(sorted_accepted[: config.loop.top_n_reports], 1):
            tm = it.test_metrics
            params_str = ", ".join(f"{k}={v}" for k, v in it.parameters.items())
            lines.append(
                f"| {rank} | {it.ticker} | {it.strategy_name} | {params_str} | "
                f"{tm.sharpe_ratio:.4f} | {tm.cagr:.4%} | {tm.max_drawdown:.4%} | {tm.num_trades} |"
            )
        lines.append("")
    else:
        lines.append("*No strategies passed validation.*")
        lines.append("")

    # Rejected candidates
    lines.append("## Rejected Candidates")
    lines.append("")
    if rejected:
        lines.append("| # | Ticker | Strategy | Parameters | Test Sharpe | Rejection Reasons |")
        lines.append("|---|--------|----------|------------|-------------|-------------------|")
        for it in rejected[:20]:  # Cap at 20
            tm = it.test_metrics
            params_str = ", ".join(f"{k}={v}" for k, v in it.parameters.items())
            reasons = "; ".join(it.rejection_reasons[:3])
            sharpe_str = f"{tm.sharpe_ratio:.4f}" if tm else "N/A"
            lines.append(
                f"| {it.iteration} | {it.ticker} | {it.strategy_name} | "
                f"{params_str} | {sharpe_str} | {reasons} |"
            )
        lines.append("")
    else:
        lines.append("*No rejected candidates (all passed or errored).*")
        lines.append("")

    # Benchmark comparison
    lines.append("## Benchmark Comparison")
    lines.append("")
    bench_iters = [it for it in state.iterations if it.strategy_name == "buy_and_hold"]
    if bench_iters:
        lines.append("| Ticker | CAGR | Volatility | Sharpe | Max Drawdown |")
        lines.append("|--------|------|------------|--------|--------------|")
        for it in bench_iters:
            tm = it.test_metrics
            if tm:
                lines.append(
                    f"| {it.ticker} | {tm.cagr:.4%} | {tm.annualized_volatility:.4%} | "
                    f"{tm.sharpe_ratio:.4f} | {tm.max_drawdown:.4%} |"
                )
        lines.append("")

    # AI research insights (optional; omitted on failure/no provider)
    insights = _ai_insights_section(state, config, provider)
    if insights:
        lines.append(insights)
        lines.append("")

    # Limitations
    lines.append("## Limitations")
    lines.append("")
    lines.append("- Backtest uses daily bars; intraday dynamics are not captured.")
    lines.append("- Transaction costs and slippage are fixed estimates; real-world costs vary.")
    lines.append("- Survivorship bias: tickers that survived the full period are included.")
    lines.append("- Past performance is not indicative of future results.")
    lines.append("- Strategies are long-only; short positions and leverage are not considered.")
    lines.append("- Parameter search is grid-based; random search may find better combinations.")
    lines.append("")

    # Next steps
    lines.append("## Next Research Steps")
    lines.append("")
    lines.append("- Expand parameter search with finer granularity around top candidates.")
    lines.append("- Add walk-forward validation to further reduce overfitting risk.")
    lines.append("- Test strategies on out-of-sample tickers not used in optimization.")
    lines.append("- Incorporate position sizing and risk management rules.")
    lines.append("- Explore ensemble approaches combining multiple accepted strategies.")
    lines.append("")

    content = "\n".join(lines)
    op.write_text(content, encoding="utf-8")
    return str(op)


def generate_results_csv(
    state: LoopState,
    output_path: str | Path = "outputs/results.csv",
) -> str:
    """Export all loop iterations to a CSV file."""
    op = Path(output_path)
    op.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for it in state.iterations:
        row = {
            "iteration": it.iteration,
            "ticker": it.ticker,
            "strategy_name": it.strategy_name,
            "parameters": str(it.parameters),
            "accepted": it.accepted,
            "rejection_reasons": "; ".join(it.rejection_reasons),
            "errors": "; ".join(it.errors),
        }
        if it.test_metrics:
            md = metrics_to_dict(it.test_metrics)
            for k, v in md.items():
                row[f"test_{k}"] = v
        if it.train_metrics:
            md = metrics_to_dict(it.train_metrics)
            for k, v in md.items():
                row[f"train_{k}"] = v
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(op, index=False)
    return str(op)


def plot_equity_curve(
    equity_curve: pd.Series,
    benchmark_equity: pd.Series | None = None,
    title: str = "Equity Curve",
    output_path: str | Path = "outputs/equity_curve.png",
) -> str:
    """Plot equity curve with optional benchmark overlay."""
    op = Path(output_path)
    op.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(equity_curve.index, equity_curve.values, label="Strategy", linewidth=1.5)
    if benchmark_equity is not None:
        ax.plot(benchmark_equity.index, benchmark_equity.values, label="Benchmark (B&H)", linewidth=1, alpha=0.7)
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio Value ($)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(op, dpi=150)
    plt.close(fig)
    return str(op)


def plot_drawdown(
    equity_curve: pd.Series,
    title: str = "Drawdown",
    output_path: str | Path = "outputs/drawdown.png",
) -> str:
    """Plot drawdown chart."""
    op = Path(output_path)
    op.parent.mkdir(parents=True, exist_ok=True)

    running_max = equity_curve.expanding().max()
    drawdown = (equity_curve / running_max) - 1

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.fill_between(drawdown.index, drawdown.values, 0, color="red", alpha=0.3)
    ax.plot(drawdown.index, drawdown.values, color="red", linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(op, dpi=150)
    plt.close(fig)
    return str(op)


def generate_all_reports(
    state: LoopState,
    config: AppConfig,
    outputs_dir: str | Path = "outputs",
    provider: Optional[LLMProvider] = None,
) -> dict[str, str]:
    """Generate all reports. Returns a dict of category -> path.

    ``provider`` enables the optional AI Research Insights section.
    """
    od = Path(outputs_dir)
    results: dict[str, str] = {}

    # Summary MD
    results["summary"] = generate_summary_md(state, config, od / "summary.md", provider=provider)

    # Results CSV
    results["csv"] = generate_results_csv(state, od / "results.csv")

    # Plots for top accepted
    accepted = [it for it in state.iterations if it.accepted]
    sorted_accepted = sorted(
        accepted,
        key=lambda x: x.test_metrics.sharpe_ratio if x.test_metrics else -999,
        reverse=True,
    )
    top_n = min(config.loop.top_n_reports, len(sorted_accepted))

    for rank, it in enumerate(sorted_accepted[:top_n], 1):
        # Need to re-run full backtest for plotting (we don't store equity curves in loop state)
        # For now, note that detailed plots need a full run
        pass

    return results
