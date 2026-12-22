from __future__ import annotations
import json
from pathlib import Path
from datetime import datetime

from .llm_client import ProposalClient
from .policy import validate_proposal
from .experiment_runner import run_candidate, append_jsonl, RESULTS


def compact_history(groups):
    out = []
    for g in groups:
        ev = g.get("evaluation", {})
        out.append({
            "method": g.get("method"),
            "evaluation": ev,
            "m_iterations": [
                {"m": r.get("m"), "iterations": r.get("iterations"),
                 "converged_reason": r.get("converged_reason"),
                 "relative_true_residual": r.get("relative_true_residual"),
                 "mesh_requirement_met": r.get("mesh_requirement_met")}
                for r in g.get("rows", [])
            ],
            "error": g.get("error"),
        })
    return out


def approval(spec, baseline=False):
    print("\n========== 待批准的实验方案 ==========")
    print(json.dumps(spec, ensure_ascii=False, indent=2))
    print("输入 APPROVE 执行；输入 REVISE 后补充修改意见；输入 STOP 停止。")
    while True:
        answer = input("你的决定：").strip()
        if answer.upper() == "APPROVE":
            return "approve", ""
        if answer.upper() == "STOP":
            return "stop", ""
        if answer.upper() == "REVISE":
            return "revise", input("请写出修改意见：").strip()
        print("请输入 APPROVE、REVISE 或 STOP。")


def run_research(m_values, kappa, max_rounds):
    RESULTS.mkdir(parents=True, exist_ok=True)
    decision_log = RESULTS / "agent_decisions.jsonl"
    client = ProposalClient()
    if not client.enabled:
        raise RuntimeError(
            "没有检测到 DEEPSEEK_API_KEY。请先配置环境变量；本项目不会把 API 密钥写入代码或日志。"
        )
    print("StokesResearchAgent 已启动。")
    print(f"研究参数：kappa={kappa}, m_values={m_values}, max_rounds={max_rounds}")
    print(f"语言模型：{client.model}")

    history = []
    baseline = {
        "method_id": "paper_baseline",
        "family": "paper",
        "alpha": 1.0,
        "constant": 1.0,
        "floor": 0.0,
        "hypothesis": "论文压力预处理器基线：sigma=(1-2*kappa)/m。",
        "expected_effect": "建立高填充率条件下的对照数据。",
    }
    decision, feedback = approval(baseline, baseline=True)
    if decision == "stop":
        print("用户停止，未运行实验。")
        return
    if decision == "revise":
        print("基线定义不可由智能体修改；将保留论文基线，修改意见作为研究背景反馈。")
    try:
        first = run_candidate(baseline, m_values, kappa)
    except Exception as exc:
        first = {"method": baseline, "rows": [], "evaluation": {"valid": False, "score": 1e9}, "error": repr(exc)}
        append_jsonl(decision_log, {"event": "baseline_failed", "error": repr(exc), "time": datetime.now().isoformat()})
        print(f"论文基线运行失败：{exc}")
        return
    history.append(first)
    append_jsonl(decision_log, {"event": "baseline_completed", "summary": compact_history([first]), "time": datetime.now().isoformat()})

    for round_index in range(1, max_rounds + 1):
        print(f"\n\n========== 智能体研究轮次 {round_index} / {max_rounds} ==========")
        revision_feedback = ""
        proposal = None
        for attempt in range(3):
            raw = client.propose(compact_history(history), feedback=revision_feedback)
            try:
                proposal = validate_proposal(raw, round_index)
                duplicate = any(
                    g.get("method", {}).get("family") == proposal["family"]
                    and abs(float(g.get("method", {}).get("alpha", -99)) - proposal["alpha"]) < 1e-9
                    and abs(float(g.get("method", {}).get("constant", -99)) - proposal["constant"]) < 1e-9
                    and abs(float(g.get("method", {}).get("floor", -99)) - proposal["floor"]) < 1e-9
                    for g in history
                )
                if duplicate:
                    raise ValueError("该参数组合已经运行过，请提出不同参数的方案")
                break
            except Exception as exc:
                revision_feedback = f"上一份提案未通过校验：{exc}。请给出符合约束的新 JSON。"
                print(revision_feedback)
        if proposal is None:
            print("连续三次未能产生有效候选，研究暂停。")
            break

        decision, user_feedback = approval(proposal)
        if decision == "stop":
            append_jsonl(decision_log, {"event": "user_stop", "round": round_index, "proposal": proposal, "time": datetime.now().isoformat()})
            print("研究已按用户要求停止。")
            break
        if decision == "revise":
            revision_feedback = user_feedback
            raw = client.propose(compact_history(history), feedback=revision_feedback)
            try:
                proposal = validate_proposal(raw, round_index)
            except Exception as exc:
                print(f"修改后的方案仍未通过校验：{exc}。本轮跳过。")
                continue
            decision, _ = approval(proposal)
            if decision != "approve":
                print("本轮未获批准，跳过。")
                continue

        append_jsonl(decision_log, {"event": "candidate_approved", "round": round_index, "proposal": proposal, "time": datetime.now().isoformat()})
        try:
            group = run_candidate(proposal, m_values, kappa)
        except Exception as exc:
            group = {"method": proposal, "rows": [], "evaluation": {"valid": False, "score": 1e9}, "error": repr(exc)}
            append_jsonl(decision_log, {"event": "candidate_failed", "round": round_index, "method": proposal, "error": repr(exc), "time": datetime.now().isoformat()})
            print(f"候选运行失败：{exc}")
        history.append(group)
        append_jsonl(decision_log, {"event": "candidate_completed", "round": round_index, "summary": compact_history([group]), "time": datetime.now().isoformat()})

    print("\n研究循环结束。请运行 python build_report.py 生成 PDF 报告。")
