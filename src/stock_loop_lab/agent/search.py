"""Agentic proposal generation with deterministic grid fallback.

The ProposalGenerator makes one LLM call to propose K candidate
(strategy, params) combinations from the EXISTING registry families, validates
them, and falls back to the remaining grid items when the LLM is unavailable,
invalid, or repetitive. ``generate_strategy_from_nl`` is the one-shot
natural-language → strategy path used by the CLI.
"""

from __future__ import annotations

from typing import Any

from stock_loop_lab.agent.parsing import JSONParseError, parse_json_response
from stock_loop_lab.agent.prompts import agentic_search_prompts, nl_strategy_prompts
from stock_loop_lab.agent.provider import LLMError, LLMProvider, complete_with_retry
from stock_loop_lab.agent.validation import normalize_proposal


class NLStrategyError(Exception):
    """Could not parse a valid strategy from a natural-language description."""


def _key(sname: str, params: dict) -> tuple:
    """Canonical key so 10 / 10.0 / "10" collapse to one (strategy, params) combo."""
    return (
        sname,
        tuple(
            sorted(
                (k, float(v) if isinstance(v, (int, float)) else str(v))
                for k, v in params.items()
            )
        ),
    )


class ProposalGenerator:
    """Global (strategy, params) proposals; the engine expands them per-ticker."""

    def __init__(self, provider: LLMProvider, config: Any, grid: list[tuple[str, dict]]):
        self.provider = provider
        self.cfg = config
        self.grid = grid
        self.grid_cursor = 0
        self.used_keys: set[tuple] = set()

    def mark_used(self, sname: str, params: dict) -> None:
        self.used_keys.add(_key(sname, params))

    def remaining_grid_count(self) -> int:
        return len(self.grid) - self.grid_cursor

    def fallback_grid_items(self, count: int) -> list[tuple[str, dict]]:
        """Deterministic: the next `count` grid items not yet used (grid order)."""
        out: list[tuple[str, dict]] = []
        while len(out) < count and self.grid_cursor < len(self.grid):
            item = self.grid[self.grid_cursor]
            self.grid_cursor += 1
            if _key(*item) not in self.used_keys:
                self.used_keys.add(_key(*item))
                out.append(item)
        return out

    def propose(self, history_text: str) -> list[tuple[str, dict]]:
        """One LLM call (K proposals), one validation retry, then grid fallback.

        Returns an empty list when the LLM fails or produces nothing valid —
        the caller tops up from the grid.
        """
        k = self.cfg.agent.proposals_per_round
        errors = ""
        for attempt in range(self.cfg.agent.max_proposal_retries + 1):
            # spec block lives in the user prompt to keep the system prompt small.
            sys_p, usr_p = _search_prompts_with_spec(history_text, k, errors)
            try:
                raw = complete_with_retry(self.provider, sys_p, usr_p)
                data = parse_json_response(raw)
                batch = data.get("proposals") if isinstance(data, dict) else data
                if not isinstance(batch, list):
                    raise JSONParseError("no 'proposals' array")
                out: list[tuple[str, dict]] = []
                errs: list[str] = []
                for p in batch[:k]:  # hard cap at K
                    name, params, e = normalize_proposal(p)
                    if e:
                        errs.extend(e)
                        continue
                    key = _key(name, params)
                    if key in self.used_keys:
                        errs.append(f"duplicate proposal {name} {params}")
                        continue
                    self.used_keys.add(key)
                    out.append((name, params))
                if out:
                    return out
                errors = "; ".join(errs or ["zero valid proposals"])
            except (JSONParseError, LLMError) as e:
                errors = f"{type(e).__name__}: {e}"
        return []


def _search_prompts_with_spec(history_text: str, k: int, errors: str) -> tuple[str, str]:
    """Build the agentic-search prompt pair with the spec in the user prompt."""
    from stock_loop_lab.agent.prompts import spec_json  # local import avoids cycles

    sys_p, usr_p = agentic_search_prompts(history_text, spec_json(), k)
    if errors:
        usr_p = usr_p + f"\n\n上次输出无效，请修正。错误：{errors}"
    return sys_p, usr_p


def generate_strategy_from_nl(
    provider: LLMProvider, config: Any, description: str
) -> tuple[str, dict]:
    """One-shot NL -> (strategy_name, params). One validation retry, then raise."""
    from stock_loop_lab.agent.prompts import spec_json  # local import avoids cycles

    errors = ""
    for _ in range(config.agent.max_proposal_retries + 1):
        sys_p, usr_p = nl_strategy_prompts(description, spec_json(), errors)
        try:
            raw = complete_with_retry(provider, sys_p, usr_p)
            name, params, e = normalize_proposal(parse_json_response(raw))
            if name is not None:
                return name, params
            errors = "; ".join(e)
        except (JSONParseError, LLMError) as e:
            errors = f"{type(e).__name__}: {e}"
    raise NLStrategyError(f"无法从描述解析出有效策略: {errors}")
