"""Command-line interface for stock-loop-lab."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from stock_loop_lab.agent.provider import NoneProvider, get_provider
from stock_loop_lab.agent.search import NLStrategyError, generate_strategy_from_nl
from stock_loop_lab.config import AppConfig, load_config
from stock_loop_lab.data import clear_synthetic_fallbacks, load_ticker_data, synthetic_fallbacks
from stock_loop_lab.loop_engine import LoopEngine, load_state_from_journal
from stock_loop_lab.reporting import generate_all_reports
from stock_loop_lab.signals import (
    check_ticker,
    format_volume_check,
    market_score,
    risk_quadrant,
    stock_state,
    suggest_action,
)

console = Console()


def _print_results(state, config, outputs_dir: str, provider=None) -> None:
    """Shared summary-table printing after a loop run."""
    accepted = [it for it in state.iterations if it.accepted]
    rejected = [it for it in state.iterations if not it.accepted and not it.errors]
    errored = [it for it in state.iterations if it.errors]

    console.print(f"\n[bold]Results:[/]")
    console.print(f"  Total iterations: {state.total_iterations}")
    console.print(f"  [green]Accepted: {len(accepted)}[/]")
    console.print(f"  [yellow]Rejected: {len(rejected)}[/]")
    console.print(f"  [red]Errored: {len(errored)}[/]")

    if state.best_candidate:
        best = state.best_candidate
        console.print(f"\n[bold cyan]Best Candidate:[/] {best.ticker} / {best.strategy_name} / {best.parameters}")
        if best.test_metrics:
            tm = best.test_metrics
            console.print(f"  Test Sharpe: {tm.sharpe_ratio:.4f}")
            console.print(f"  Test CAGR: {tm.cagr:.4%}")
            console.print(f"  Test Max Drawdown: {tm.max_drawdown:.4%}")
            console.print(f"  Test Trades: {tm.num_trades}")

    if accepted:
        table = Table(title="Accepted Candidates")
        table.add_column("#", style="cyan")
        table.add_column("Ticker")
        table.add_column("Strategy")
        table.add_column("Parameters")
        table.add_column("Sharpe")
        table.add_column("CAGR")
        table.add_column("MaxDD")
        for i, it in enumerate(
            sorted(accepted, key=lambda x: x.test_metrics.sharpe_ratio if x.test_metrics else 0, reverse=True)[:10], 1
        ):
            tm = it.test_metrics
            params = ", ".join(f"{k}={v}" for k, v in it.parameters.items())
            table.add_row(
                str(i), it.ticker, it.strategy_name, params,
                f"{tm.sharpe_ratio:.4f}" if tm else "N/A",
                f"{tm.cagr:.4%}" if tm else "N/A",
                f"{tm.max_drawdown:.4%}" if tm else "N/A",
            )
        console.print(table)

    console.print("\n[bold]Generating reports...[/]")
    report_paths = generate_all_reports(state, config, outputs_dir, provider=provider)
    for category, path in report_paths.items():
        console.print(f"  {category}: [bold]{path}[/]")

    if synthetic_fallbacks:
        console.print(
            f"[yellow]Warning: no real market data available — synthetic "
            f"fallback used for: {sorted(synthetic_fallbacks)}[/]"
        )


def cmd_run(args: argparse.Namespace) -> int:
    """Run the loop engine."""
    config_path = args.config
    console.print(f"[bold blue]Loading config:[/] {config_path}")
    config = load_config(config_path)

    console.print(f"[bold]Tickers:[/] {', '.join(config.data.tickers)}")
    console.print(f"[bold]Date range:[/] {config.data.start_date} → {config.data.end_date or 'today'}")
    console.print(f"[bold]Max iterations:[/] {config.loop.max_iterations}")

    engine = LoopEngine(config, outputs_dir=args.outputs or "outputs")
    console.print("\n[bold green]Running loop engine...[/]\n")
    state = engine.run()

    # Print summary + reports
    _print_results(state, config, args.outputs or "outputs", provider=engine.provider)

    console.print("\n[bold green]Done.[/]")
    return 0


def _journal_to_state(outputs_dir: str):
    """Load the journal and config for report commands."""
    journal_path = Path(outputs_dir) / "loop_journal.jsonl"
    if not journal_path.exists():
        console.print(f"[red]No journal found at {journal_path}[/]")
        return None, None
    console.print(f"[bold]Reading journal:[/] {journal_path}")
    state = load_state_from_journal(journal_path)
    return state, journal_path


def cmd_report(args: argparse.Namespace) -> int:
    """Regenerate report from the latest loop journal (full metrics)."""
    state, journal_path = _journal_to_state(args.outputs or "outputs")
    if state is None:
        return 1
    config = load_config(args.config if hasattr(args, "config") and args.config else None)

    provider = None
    if getattr(args, "ai", False):
        provider = get_provider(config.llm)
        if isinstance(provider, NoneProvider):
            console.print("[yellow]No LLM provider available; skipping AI insights.[/]")

    report_paths = generate_all_reports(state, config, args.outputs or "outputs", provider=provider)
    for category, path in report_paths.items():
        console.print(f"  {category}: [bold]{path}[/]")

    console.print("\n[bold green]Report regenerated.[/]")
    return 0


def cmd_insights(args: argparse.Namespace) -> int:
    """Regenerate reports from the journal with the AI Research Insights section."""
    state, journal_path = _journal_to_state(args.outputs or "outputs")
    if state is None:
        return 1
    config = load_config(args.config)
    provider = get_provider(config.llm)
    if isinstance(provider, NoneProvider):
        console.print(
            "[red]No LLM provider available. Set llm.provider in the config, "
            "install `anthropic` (pip install -e '.[llm]') or start Ollama.[/]"
        )
        return 2

    report_paths = generate_all_reports(state, config, args.outputs or "outputs", provider=provider)
    for category, path in report_paths.items():
        console.print(f"  {category}: [bold]{path}[/]")

    console.print("\n[bold green]Report with AI insights generated.[/]")
    return 0


def cmd_nl_strategy(args: argparse.Namespace) -> int:
    """One-shot: natural-language strategy description → backtest → report."""
    config = load_config(args.config)
    provider = get_provider(config.llm)
    if isinstance(provider, NoneProvider):
        console.print(
            "[red]No LLM provider available. Set llm.provider in the config, "
            "install `anthropic` (pip install -e '.[llm]') or start Ollama.[/]"
        )
        return 2

    console.print(f"[bold]Parsing strategy from:[/] {args.description}")
    try:
        name, params = generate_strategy_from_nl(provider, config, args.description)
    except NLStrategyError as e:
        console.print(f"[red]{e}[/]")
        return 1
    console.print(f"[bold cyan]Parsed strategy:[/] {name} {params}")

    engine = LoopEngine(config, outputs_dir=args.outputs or "outputs")
    state = engine.run_fixed(name, params)
    _print_results(state, config, args.outputs or "outputs", provider=provider)

    console.print("\n[bold green]Done.[/]")
    return 0


def cmd_signal(args: argparse.Namespace) -> int:
    """Daily signal check: market regime + momentum + volume + action."""
    clear_synthetic_fallbacks()
    config = load_config(args.config)
    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()] or config.data.tickers
    held = {t.strip().upper(): True for t in (args.held or "").split(",") if t.strip()}

    def _load(t):
        return load_ticker_data(
            t,
            args.start_date,
            config.data.end_date,
            config.data.interval,
            csv_dir=config.data.csv_dir if config.data.csv_dir else None,
            allow_synthetic_fallback=True,
        )

    # ---- 市场层：QQQ / SOXX 联合评分 ----
    market_lines = []
    for bench in ["QQQ", "SOXX"]:
        try:
            bdf = _load(bench)
            score, conds = market_score(bdf)
            on = ", ".join(k for k, v in conds.items() if v)
            market_lines.append(f"{bench:6s} 评分 {score}/5  满足: {on or '无'}")
        except Exception as e:
            market_lines.append(f"{bench:6s} 数据失败: {e}")

    q_score = int(market_lines[0].split("评分 ")[1].split("/")[0]) if "评分" in market_lines[0] else 0
    s_score = int(market_lines[1].split("评分 ")[1].split("/")[0]) if len(market_lines) > 1 and "评分" in market_lines[1] else 0
    quadrant = risk_quadrant(q_score, s_score)

    console.print(f"[bold]信号检查 ({args.start_date} → 今)[/]")
    console.print("[bold]市场层:[/]")
    for line in market_lines:
        console.print(f"  {line}")
    console.print(f"  → 象限: [bold cyan]{quadrant}[/]  (强=评分≥3)")
    console.print("")

    # ---- 个股层 ----
    for t in tickers:
        try:
            df = _load(t)
        except Exception as e:
            console.print(f"[red]{t}: 数据加载失败 — {e}[/]")
            continue
        vc = check_ticker(df, ticker=t)
        state = stock_state(df)
        action = suggest_action(vc.signal, state, quadrant, held=held.get(t, False))
        lines = format_volume_check(vc).split("\n")
        lines[0] += f" | 状态: {state} | 动作: [bold]{action}[/]"
        console.print("\n".join(lines))
        console.print("")

    if synthetic_fallbacks:
        console.print(
            f"[yellow]Warning: no real market data available — synthetic fallback "
            f"used for: {sorted(synthetic_fallbacks)}[/]"
        )
    console.print(
        "[dim]动作枚举: HOLD / REDUCE_25 / REDUCE_50 / EXIT / PROBE_25 / ADD_25；"
        "每天最多一个批次；--held 标记持仓(逗号分隔)后动作才区分持仓/空仓。[/]"
    )
    return 0


def cmd_clean_outputs(args: argparse.Namespace) -> int:
    """Remove all output files."""
    import shutil

    od = Path(args.outputs or "outputs")
    if od.exists():
        for item in od.iterdir():
            if item.name == ".gitkeep":
                continue
            if item.is_file():
                item.unlink()
            elif item.is_dir():
                shutil.rmtree(item)
        console.print(f"[bold green]Cleaned outputs in {od}[/]")
    else:
        console.print(f"[yellow]Outputs directory {od} does not exist.[/]")
    return 0


def main() -> None:
    """Entry point for the stock-loop CLI."""
    parser = argparse.ArgumentParser(
        description="stock-loop-lab: local loop-engineering for stock research",
    )
    subparsers = parser.add_subparsers(dest="command", help="Subcommands")

    # run
    run_parser = subparsers.add_parser("run", help="Run the loop engine")
    run_parser.add_argument("--config", "-c", default="configs/example.yaml", help="Path to config YAML")
    run_parser.add_argument("--outputs", "-o", default="outputs", help="Outputs directory")

    # report
    report_parser = subparsers.add_parser("report", help="Regenerate reports from journal")
    report_parser.add_argument("--latest", action="store_true", help="Use latest journal (default)")
    report_parser.add_argument("--ai", action="store_true", help="Include the AI Research Insights section")
    report_parser.add_argument("--config", "-c", default="configs/example.yaml", help="Path to config YAML")
    report_parser.add_argument("--outputs", "-o", default="outputs", help="Outputs directory")

    # insights
    insights_parser = subparsers.add_parser("insights", help="Regenerate reports with the AI Research Insights section")
    insights_parser.add_argument("--config", "-c", default="configs/example.yaml", help="Path to config YAML")
    insights_parser.add_argument("--outputs", "-o", default="outputs", help="Outputs directory")

    # nl-strategy
    nl_parser = subparsers.add_parser(
        "nl-strategy",
        help="One-shot natural-language strategy → backtest → report",
    )
    nl_parser.add_argument("description", help="Strategy idea in natural language (中文/English)")
    nl_parser.add_argument("--config", "-c", default="configs/example.yaml", help="Path to config YAML")
    nl_parser.add_argument("--outputs", "-o", default="outputs", help="Outputs directory")

    # signal
    signal_parser = subparsers.add_parser(
        "signal",
        help="Daily signal check: momentum + panic/bounce volume comparison",
    )
    signal_parser.add_argument("--tickers", "-t", default="", help="Comma-separated tickers (default: config)")
    signal_parser.add_argument("--held", default="", help="Comma-separated tickers currently held (for action suggestions)")
    signal_parser.add_argument("--start-date", default="2025-01-01", help="Data start date for the signal window")
    signal_parser.add_argument("--config", "-c", default="configs/example.yaml", help="Path to config YAML")

    # clean-outputs
    clean_parser = subparsers.add_parser("clean-outputs", help="Remove output files")
    clean_parser.add_argument("--outputs", "-o", default="outputs", help="Outputs directory")

    args = parser.parse_args()

    if args.command == "run":
        sys.exit(cmd_run(args))
    elif args.command == "report":
        sys.exit(cmd_report(args))
    elif args.command == "insights":
        sys.exit(cmd_insights(args))
    elif args.command == "nl-strategy":
        sys.exit(cmd_nl_strategy(args))
    elif args.command == "signal":
        sys.exit(cmd_signal(args))
    elif args.command == "clean-outputs":
        sys.exit(cmd_clean_outputs(args))
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
