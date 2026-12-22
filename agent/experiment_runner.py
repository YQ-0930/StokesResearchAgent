from __future__ import annotations
import csv
import json
import os
from pathlib import Path
from datetime import datetime

from config import Config
from solver_paper_repro_final import solve_stokes_paper
from .policy import evaluate_group

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def append_jsonl(path: Path, record: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def append_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def run_candidate(spec: dict, m_values: list[int], kappa: float, epp_hint: int = 4) -> dict:
    """Run one method over the complete m-series; returns auditable results."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate_dir = RESULTS / "runs" / f"{stamp}_{spec['method_id']}"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in m_values:
        cfg = Config(m=int(m), kappa=float(kappa), gmsh_verbose=False)
        print("\n" + "=" * 72)
        print(f"候选方法 {spec['method_id']} | kappa={kappa} | m={m}")
        print("=" * 72)
        try:
            _solution, result, _mesh = solve_stokes_paper(cfg, method_spec=spec, result_csv=None)
        except Exception as exc:
            error_record = {"m": int(m), "kappa": float(kappa), "method_id": spec["method_id"], "error": repr(exc)}
            append_jsonl(candidate_dir / "results.jsonl", {"event": "case_failed", **error_record})
            print(f"m={m} 实验失败：{exc}")
            break
        result["candidate_dir"] = str(candidate_dir.relative_to(ROOT))
        result["timestamp"] = datetime.now().isoformat(timespec="seconds")
        rows.append(result)
        # Save after every m so interruption does not erase completed runs.
        append_jsonl(candidate_dir / "results.jsonl", result)
        append_csv(RESULTS / "all_experiments.csv", [result])
    score = evaluate_group(rows)
    error = None if len(rows) == len(m_values) else "one or more m cases failed before producing a valid result"
    if error:
        score = {"valid": False, "score": 1.0e9, "max_iterations": max([int(r.get("iterations", 0)) for r in rows], default=0), "iteration_range": None}
    group = {
        "method": spec,
        "kappa": kappa,
        "m_values": m_values,
        "rows": rows,
        "evaluation": score,
        "error": error,
        "candidate_dir": str(candidate_dir.relative_to(ROOT)),
    }
    append_jsonl(RESULTS / "candidate_summary.jsonl", group)
    return group
