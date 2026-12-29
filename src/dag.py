from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.config import CausalConfig, DEFAULT_CONFIG


@dataclass(frozen=True)
class CausalDAGSummary:
    """Structured summary of the causal DAG and identified adjustment sets."""

    nodes: list[str]
    edges: list[tuple[str, str]]
    treatment: str
    outcome: str
    confounders: list[str]
    is_acyclic: bool
    backdoor_set: list[str]
    dot_graph: str
    dowhy_used: bool
    estimand_description: str


def get_dag_edges(cfg: CausalConfig | None = None) -> list[tuple[str, str]]:
    """Return the causal DAG edges mapping pricing, confounders, and revenue."""
    cfg = cfg or DEFAULT_CONFIG
    treatment = cfg.treatment_col
    outcome = cfg.target_col
    edges = [
        ("demand", treatment),
        ("demand", outcome),
        ("demand", cfg.price_col),
        ("competitor_price", treatment),
        ("competitor_price", outcome),
        ("competitor_price", cfg.price_col),
        ("seasonality", "demand"),
        ("seasonality", outcome),
        (treatment, cfg.price_col),
        (cfg.price_col, outcome),
        (treatment, outcome),
    ]
    return edges


def get_confounders(cfg: CausalConfig | None = None) -> list[str]:
    """Return the configured confounding variables."""
    cfg = cfg or DEFAULT_CONFIG
    return list(cfg.confounders)


def is_acyclic(edges: list[tuple[str, str]]) -> bool:
    """Verify via Kahn's topological sort that the directed graph has no cycles."""
    nodes: set[str] = set()
    adj: dict[str, list[str]] = {}
    in_degree: dict[str, int] = {}

    for u, v in edges:
        nodes.add(u)
        nodes.add(v)
        adj.setdefault(u, []).append(v)
        in_degree[v] = in_degree.get(v, 0) + 1
        in_degree.setdefault(u, 0)

    queue = deque([n for n in nodes if in_degree[n] == 0])
    visited = 0
    while queue:
        curr = queue.popleft()
        visited += 1
        for nxt in adj.get(curr, []):
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    return visited == len(nodes)


def to_dot_graph(
    edges: list[tuple[str, str]],
    treatment: str,
    outcome: str,
    confounders: list[str],
) -> str:
    """Render the causal DAG in Graphviz DOT format."""
    lines = [
        "digraph CausalPricingDAG {",
        '  rankdir=LR;',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica"];',
        f'  "{treatment}" [fillcolor="#dbeafe", color="#2563eb", penwidth=2];',
        f'  "{outcome}" [fillcolor="#dcfce7", color="#16a34a", penwidth=2];',
    ]
    for conf in confounders:
        lines.append(f'  "{conf}" [fillcolor="#fef3c7", color="#d97706"];')
    for u, v in edges:
        lines.append(f'  "{u}" -> "{v}";')
    lines.append("}")
    return "\n".join(lines)


def build_causal_dag(
    df: pd.DataFrame | None = None,
    cfg: CausalConfig | None = None,
) -> CausalDAGSummary:
    """Construct and validate the causal DAG (using DoWhy when available)."""
    cfg = cfg or DEFAULT_CONFIG
    edges = get_dag_edges(cfg)
    confounders = get_confounders(cfg)
    acyclic = is_acyclic(edges)
    if not acyclic:
        raise ValueError("Causal graph contains a cycle and is not a valid DAG.")

    nodes = sorted({n for edge in edges for n in edge})
    dot_graph = to_dot_graph(
        edges=edges,
        treatment=cfg.treatment_col,
        outcome=cfg.target_col,
        confounders=confounders,
    )

    dowhy_used = False
    estimand_desc = (
        f"Backdoor adjustment for {cfg.treatment_col} -> {cfg.target_col} "
        f"controlling for {confounders}"
    )

    # Optional DoWhy integration if installed in the environment
    if df is not None:
        try:
            from dowhy import CausalModel  # type: ignore

            available_cols = set(df.columns)
            filtered_edges = [
                (u, v) for u, v in edges if u in available_cols and v in available_cols
            ]
            filtered_dot = to_dot_graph(
                edges=filtered_edges,
                treatment=cfg.treatment_col,
                outcome=cfg.target_col,
                confounders=[c for c in confounders if c in available_cols],
            )
            model = CausalModel(
                data=df,
                treatment=cfg.treatment_col,
                outcome=cfg.target_col,
                graph=filtered_dot,
            )
            estimand: Any = model.identify_effect(proceed_when_unidentifiable=True)
            dowhy_used = True
            estimand_desc = str(estimand).splitlines()[0]
        except ImportError:
            pass

    return CausalDAGSummary(
        nodes=nodes,
        edges=edges,
        treatment=cfg.treatment_col,
        outcome=cfg.target_col,
        confounders=confounders,
        is_acyclic=acyclic,
        backdoor_set=confounders,
        dot_graph=dot_graph,
        dowhy_used=dowhy_used,
        estimand_description=estimand_desc,
    )
