"""Candidate whitelist and objective function.

The LLM may choose parameters only inside this controlled family. It cannot
write or execute arbitrary Python source code.
"""
from __future__ import annotations

import math

ALLOWED_FAMILIES = {"power_law", "regularized_throat"}


def validate_proposal(raw: dict, round_index: int) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("智能体返回值必须是 JSON 对象")
    family = str(raw.get("family", "")).strip()
    if family not in ALLOWED_FAMILIES:
        raise ValueError(f"family 必须属于 {sorted(ALLOWED_FAMILIES)}")

    alpha = float(raw.get("alpha", 1.0))
    constant = float(raw.get("constant", 1.0))
    floor = float(raw.get("floor", 0.06 if family == "regularized_throat" else 0.0))
    if not (0.25 <= alpha <= 1.75):
        raise ValueError("alpha 超出允许范围 [0.25, 1.75]")
    if not (0.4 <= constant <= 2.0):
        raise ValueError("constant 超出允许范围 [0.4, 2.0]")
    if family == "regularized_throat" and not (0.02 <= floor <= 0.20):
        raise ValueError("regularized_throat 的 floor 必须在 [0.02, 0.20]")
    if family == "power_law":
        floor = 0.0

    method_id = str(raw.get("method_id", f"agent_r{round_index}_{family}_a{alpha:.2f}_c{constant:.2f}"))
    method_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in method_id)[:64]
    if not method_id:
        method_id = f"agent_r{round_index}_{family}"
    return {
        "method_id": method_id,
        "family": family,
        "alpha": alpha,
        "constant": constant,
        "floor": floor,
        "hypothesis": str(raw.get("hypothesis", "通过调整压力尺度改善高填充率下的 Schur 近似。"))[:1200],
        "expected_effect": str(raw.get("expected_effect", "降低不同 m 下的最大迭代次数并减小波动。"))[:800],
    }


def evaluate_group(rows: list[dict]) -> dict:
    """Score one candidate across all requested m values.

    Invalid mesh, failed PETSc convergence, or true residual > 1e-8 is a hard
    failure. A lower max iteration count is preferred; range is a secondary
    stability penalty.
    """
    valid = bool(rows)
    for r in rows:
        if not bool(r.get("mesh_requirement_met", False)):
            valid = False
        if int(r.get("converged_reason", -1)) <= 0:
            valid = False
        if float(r.get("relative_true_residual", math.inf)) > 1.0e-8:
            valid = False
    iters = [int(r.get("iterations", 10**9)) for r in rows]
    if not valid:
        return {"valid": False, "score": 1.0e9, "max_iterations": max(iters, default=10**9), "iteration_range": 10**9}
    max_it = max(iters)
    spread = max(iters) - min(iters)
    mean_it = sum(iters) / len(iters)
    # Stability is the primary aim; max iteration count is primary, spread secondary.
    score = max_it + 0.35 * spread + 0.05 * mean_it
    return {"valid": True, "score": score, "max_iterations": max_it, "iteration_range": spread, "mean_iterations": mean_it}
