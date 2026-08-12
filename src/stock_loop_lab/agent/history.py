"""Compact journal digest for the LLM.

NOTE: this module must NOT import stock_loop_lab.loop_engine at runtime —
loop_engine imports the agent package, so that would be a circular import.
Types are only used under TYPE_CHECKING; access is duck-typed on the
LoopIteration/LoopState attributes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from stock_loop_lab.loop_engine import LoopIteration, LoopState


def format_iteration_line(it: Any, number: int) -> str:
    """One compact line: status, key metrics, params."""
    tm = it.train_metrics
    em = it.test_metrics
    if it.accepted:
        status = "ACCEPTED"
    elif it.rejection_reasons:
        status = "REJECTED(" + ",".join(r.split(":")[0] for r in it.rejection_reasons[:2]) + ")"
    else:
        status = "ERROR"
    train_s = f"{tm.sharpe_ratio:.2f}" if tm else "n/a"
    test_s = f"{em.sharpe_ratio:.2f}" if em else "n/a"
    test_cagr = f"{em.cagr:.3f}" if em else "n/a"
    test_dd = f"{em.max_drawdown:.3f}" if em else "n/a"
    return (
        f"[{number}] {it.ticker} {it.strategy_name} {it.parameters} "
        f"train_s={train_s} test_s={test_s} test_cagr={test_cagr} test_dd={test_dd} {status}"
    )


def format_history(state: Any, window: int) -> str:
    """The last `window` iterations as a compact digest (oldest first)."""
    its = state.iterations[-window:]
    start_number = max(1, len(state.iterations) - len(its) + 1)
    return "\n".join(
        format_iteration_line(it, start_number + idx) for idx, it in enumerate(its)
    )
