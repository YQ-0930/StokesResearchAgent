from __future__ import annotations
import csv, json, os
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "results" / "all_experiments.csv"
SUMMARY_PATH = ROOT / "results" / "candidate_summary.jsonl"
OUT = ROOT / "reports" / "StokesResearchAgent_report.pdf"
PLOT = ROOT / "reports" / "iterations_vs_m.png"


def read_csv():
    if not CSV_PATH.exists():
        return []
    with CSV_PATH.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_jsonl(path):
    if not path.exists():
        return []
    rows=[]
    for line in path.read_text(encoding="utf-8").splitlines():
        try: rows.append(json.loads(line))
        except json.JSONDecodeError: pass
    return rows


def make_plot(rows):
    if not rows:
        return False
    grouped=defaultdict(list)
    for r in rows:
        try:
            grouped[r.get("method_id", "unknown")].append((int(r["m"]), int(r["iterations"]), int(r.get("converged_reason", -1))))
        except (KeyError, ValueError):
            continue
    if not grouped:
        return False
    # Separate curves by both method and kappa; never mix different kappa campaigns.
    grouped2=defaultdict(list)
    for r in rows:
        try:
            grouped2[(r.get("method_id", "unknown"), r.get("kappa", ""))].append((int(r["m"]), int(r["iterations"]), int(r.get("converged_reason", -1))))
        except (KeyError, ValueError):
            continue
    plt.figure(figsize=(7.2,4.2))
    for (method, kappa), vals in sorted(grouped2.items()):
        vals=sorted(vals)
        xs=[v[0] for v in vals]
        ys=[v[1] if v[2] > 0 else float("nan") for v in vals]
        plt.plot(xs, ys, marker="o", label=f"{method} (k={kappa})")
    plt.xlabel("Pillar density parameter m")
    plt.ylabel("FGMRES iterations (all recorded runs)")
    plt.title("Iteration count versus m at fixed kappa")
    plt.grid(True, alpha=0.3)
    plt.figtext(
        0.5, 0.01,
        "Note: Some runs did not pass the strict true-residual criterion (1e-8).",
        ha="center", fontsize=7
    )
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(PLOT, dpi=180)
    plt.close()
    return True


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows=read_csv()
    summaries=read_jsonl(SUMMARY_PATH)
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name="CNTitle", parent=styles["Title"], fontName="STSong-Light", fontSize=18, leading=24, alignment=TA_CENTER))
    styles.add(ParagraphStyle(name="CNHeading", parent=styles["Heading2"], fontName="STSong-Light", fontSize=13, leading=18, spaceBefore=8, spaceAfter=6))
    styles.add(ParagraphStyle(name="CNBody", parent=styles["BodyText"], fontName="STSong-Light", fontSize=9, leading=14))
    styles.add(ParagraphStyle(name="CNsmall", parent=styles["BodyText"], fontName="STSong-Light", fontSize=7, leading=10))
    story=[]
    story.append(Paragraph("StokesResearchAgent 自主数学研究实验报告", styles["CNTitle"]))
    story.append(Spacer(1,5*mm))
    story.append(Paragraph("研究目标：在固定较大 κ 的条件下，比较不同压力尺度模型对 Stokes 离散系统 FGMRES 迭代次数随 m 增长的影响。研究结果属于数值实验观察，不构成数学证明。", styles["CNBody"]))
    story.append(Spacer(1,3*mm))
    story.append(Paragraph("1. 项目方法", styles["CNHeading"]))
    story.append(Paragraph("基线采用论文的压力逆和 M_p^{-1} + σ^{-2}L_p^{-1}，其中 σ=(1-2κ)/m。智能体仅能在受限参数族内提出候选：power_law 对应 σ=c(1-2κ)^α/m；regularized_throat 对应 σ=c max(1-2κ,δ)^α/m。每个候选在相同 κ 和 m 序列上运行，并检查网格喉道分辨率、PETSc 收敛原因及真实相对残差。", styles["CNBody"]))
    story.append(Paragraph("2. 论文已有的高填充率参考结果", styles["CNHeading"]))
    story.append(Paragraph("论文第 5.6 节报告的 FGMRES 迭代次数如下。该表是论文中的参考数据，不是本项目新运行得到的结果；它表明固定 κ 时 m=8 与 m=16 的迭代次数接近，而 κ 接近 1/2 时迭代次数明显增大。", styles["CNBody"]))
    ref_data=[["κ", "m=8", "m=16"],["0.40","35","36"],["0.45","57","59"],["0.47","86","86"],["0.48","121","122"],["0.49","233","236"]]
    ref_table=Table(ref_data, colWidths=[25*mm,25*mm,25*mm])
    ref_table.setStyle(TableStyle([("FONTNAME",(0,0),(-1,-1),"STSong-Light"),("FONTSIZE",(0,0),(-1,-1),8),("BACKGROUND",(0,0),(-1,0),colors.lightgrey),("GRID",(0,0),(-1,-1),0.35,colors.grey),("ALIGN",(0,0),(-1,-1),"CENTER")]))
    story.append(ref_table)
    story.append(Paragraph("3. 本项目实验统计", styles["CNHeading"]))
    if not rows:
        story.append(Paragraph("目前没有检测到 results/all_experiments.csv 中的数值结果。请先运行 run_agent.py 完成基线与候选实验，再重新生成报告。", styles["CNBody"]))
    else:
        kappas=sorted(set(r.get("kappa", "") for r in rows))
        ms=sorted(set(r.get("m", "") for r in rows), key=lambda x:int(x))
        story.append(Paragraph(f"实验记录数：{len(rows)}；κ：{', '.join(kappas)}；m：{', '.join(ms)}。", styles["CNBody"]))
        header=["方法", "m", "迭代次数", "收敛原因", "真实相对残差", "网格检查"]
        data=[header]
        for r in rows:
            data.append([r.get("method_id",""),r.get("m",""),r.get("iterations",""),r.get("converged_reason",""),f"{float(r.get('relative_true_residual',float('nan'))):.2e}",str(r.get("mesh_requirement_met",""))])
        t=Table(data, repeatRows=1, colWidths=[35*mm,12*mm,19*mm,18*mm,35*mm,18*mm])
        t.setStyle(TableStyle([
            ("FONTNAME",(0,0),(-1,-1),"STSong-Light"),("FONTSIZE",(0,0),(-1,-1),6.5),
            ("BACKGROUND",(0,0),(-1,0),colors.lightgrey),("GRID",(0,0),(-1,-1),0.35,colors.grey),
            ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("ALIGN",(1,1),(-1,-1),"CENTER"),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.whitesmoke])]))
        story.append(Spacer(1,2*mm)); story.append(t)
        if make_plot(rows):
            story.append(Spacer(1,4*mm)); story.append(Image(str(PLOT), width=165*mm, height=96*mm))
    story.append(Paragraph("4. 智能体迭代记录", styles["CNHeading"]))

    if not summaries:
        story.append(Paragraph("尚无候选方法汇总记录。", styles["CNBody"]))
    else:
        for i, s in enumerate(summaries, 1):
            method = s.get("method", {})
            ev = s.get("evaluation", {})
            method_id = method.get("method_id", "unknown")

            # 找到当前方法对应的全部实验
            method_rows = [
                r for r in rows
                if r.get("method_id") == method_id
            ]

            # 按照项目的三个验收条件检查实验
            valid_rows = []
            invalid_count = 0

            for r in method_rows:
                try:
                    reason = int(r.get("converged_reason", -1))
                    residual = float(r.get("relative_true_residual", "nan"))
                    mesh_ok = str(
                        r.get("mesh_requirement_met", "")
                    ).strip().lower() in ("true", "1", "yes")

                    passed = (
                        reason > 0
                        and residual <= 1e-8
                        and mesh_ok
                    )

                    if passed:
                        valid_rows.append(r)
                    else:
                        invalid_count += 1

                except (ValueError, TypeError):
                    invalid_count += 1

            # 只对通过严格验收的实验计算迭代范围
            if len(valid_rows) >= 2:
                valid_iterations = [
                    int(r["iterations"]) for r in valid_rows
                ]
                iteration_range = (
                    max(valid_iterations) - min(valid_iterations)
                )
                range_text = str(iteration_range)
            else:
                range_text = "不适用（通过实验不足两组）"

            text = (
                f"第 {i} 个候选：{method_id}；"
                f"模型={method.get('family', '')}；"
                f"α={method.get('alpha', '')}，"
                f"c={method.get('constant', '')}，"
                f"δ={method.get('floor', '')}；"
                f"严格验收通过={len(valid_rows)}/{len(method_rows)}；"
                f"未通过={invalid_count}；"
                f"有效实验迭代波动范围={range_text}。"
            )

            story.append(Paragraph(text, styles["CNBody"]))

            if method.get("hypothesis"):
                hypothesis = str(method["hypothesis"])

                hypothesis = hypothesis.replace(
                    "所有试验的网格要求与真实残差检查均通过",
                    "多数实验的网格检查通过，部分实验的真实相对残差未达到验收阈值"
                )

                story.append(
                    Paragraph(
                        "研究假设：" + hypothesis,
                        styles["CNsmall"]
                    )
                )
    story.append(Paragraph("5. 结果解释与限制", styles["CNHeading"]))
    story.append(Paragraph(
        "本项目在 κ=0.48、m=2,4,8 的条件下，对论文基线和五组正则化压力尺度参数进行了比较。"
        "实验结果表明，当前测试的 regularized_throat 参数组合均未能明显改善论文基线的迭代表现。"
        "部分参数组合还导致迭代次数进一步增加。尤其是在 m=4,8 时，论文基线的迭代次数分别为 1052 和 1077，"
        "说明当前实现下，求解效率仍然受到较大影响。",
        styles["CNBody"]
    ))

    story.append(Paragraph(
        "因此，本轮研究没有找到能够明显降低迭代次数并改善其随 m 变化表现的压力尺度模型。"
        "实验表明，简单调整正则化下界、缩放系数和幂指数，并不足以解决当前问题。"
        "这一结果为后续扩大候选方法范围、改进压力预处理结构提供了实验依据。",
        styles["CNBody"]
    ))

    story.append(Paragraph(
        "验收标准：只有 PETSc 收敛原因大于零、真实相对残差不超过 1e-8，"
        "且喉道网格检查通过，实验才计入严格验收通过的结果。"
        "因此，PETSc 返回收敛原因 2 并不意味着该实验一定通过全部验收条件。"
        "未通过严格验收的实验仍保留其迭代次数，用于诊断性比较，但不能作为有效算法性能的证据。",
        styles["CNBody"]
    ))

    story.append(Paragraph(
        "当前候选族只改变压力尺度模型，属于受限参数化探索。"
        "即使某个候选在有限 m 序列上表现更好，也不能据此宣称对所有 m 或所有几何具有鲁棒性。"
        "后续应增加 m、κ、网格加密和不同几何的独立验证。",
        styles["CNBody"]
    ))
    story.append(Paragraph("6. 复现信息", styles["CNHeading"]))
    story.append(Paragraph("求解器基础：DOLFINx + PETSc + HYPRE BoomerAMG；离散：Taylor–Hood P2–P1；外层：右预条件 FGMRES；FieldSplit：upper Schur。运行参数、候选配置和逐次结果保存在 results/ 目录。请将本报告与对应代码版本及原始 JSONL/CSV 一并归档。", styles["CNBody"]))
    doc=SimpleDocTemplate(str(OUT), pagesize=A4, rightMargin=16*mm, leftMargin=16*mm, topMargin=15*mm, bottomMargin=15*mm)
    doc.build(story)
    print(f"PDF 已生成：{OUT}")

if __name__ == "__main__":
    main()
