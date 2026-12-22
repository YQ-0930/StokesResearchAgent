"""论文算法复现主程序（独立文件，不覆盖 solver.py）。

论文算法主线：
  Taylor-Hood P2-P1 + 右预条件 FGMRES + FieldSplit upper Schur；
  速度块用一次 HYPRE BoomerAMG V-cycle；
  压力块用 AMG(Mp) + AMG(sigma_epsilon^2 Lp) 的 inverse-sum。

运行：conda activate fenicsx-env && python solver_paper_repro_final.py
本文件把结果追加到 paper_results.csv，不覆盖原 results.csv。
"""
import csv
import os
import time
import numpy as np
from petsc4py import PETSc
from dolfinx import fem
from dolfinx.fem.petsc import assemble_matrix, assemble_vector, apply_lifting, set_bc

from config import Config
from geometry import INLET_TAG, WALL_TAG, PILLAR_TAG
from mesh_builder import build_mesh
from stokes_problem import build_spaces, build_weak_form
from pressure_preconditioner_paper import build_pressure_matrices, PressureInverseSumPC

from condition_estimator import estimate_condition_number

# 网格对照实验开关
MESH_MODE = "distance_threshold"

def _normalise_collapse_map(mapping):
    if isinstance(mapping, tuple):
        mapping = mapping[0]
    return np.asarray(mapping, dtype=PETSc.IntType).ravel()


def _append_csv(row, filename="paper_results_final.csv"):
    """追加写入独立 CSV；不改写原来的 results.csv。"""
    exists = os.path.exists(filename) and os.path.getsize(filename) > 0
    with open(filename, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def solve_stokes_paper(cfg: Config, method_spec=None, result_csv="paper_results_final.csv"):
    cfg.validate()
    method_spec = method_spec or {"method_id": "paper_baseline", "family": "paper", "alpha": 1.0, "constant": 1.0, "floor": 0.0}
    print("\n========== StokesResearchAgent 数值实验 ==========")
    print("外层：右预条件 FGMRES，rtol=1e-8，restart=1000")
    print("分块：PETSc FieldSplit / upper Schur")
    print("速度：HYPRE BoomerAMG，HMIS / ext+i / P_max=4 / 1 V-cycle")
    print("压力：AMG(Mp) + AMG(sigma_epsilon^2 * Lp)")
    print("====================================")

    t0 = time.perf_counter()
    mesh, facet_tags, mesh_stats = build_mesh(
        cfg, mesh_mode=MESH_MODE
    )
    mesh_time = time.perf_counter() - t0

    W = build_spaces(mesh)
    a, L = build_weak_form(mesh, W, cfg)
    V, velocity_map_raw = W.sub(0).collapse()
    Q, pressure_map_raw = W.sub(1).collapse()
    velocity_map = _normalise_collapse_map(velocity_map_raw)
    pressure_map = _normalise_collapse_map(pressure_map_raw)

    fdim = mesh.topology.dim - 1
    inlet_facets = facet_tags.find(INLET_TAG)
    solid_facets = np.unique(np.concatenate((
        facet_tags.find(WALL_TAG), facet_tags.find(PILLAR_TAG)
    ))).astype(np.int32)
    if len(inlet_facets) == 0:
        raise RuntimeError("入口边界为空，请检查 INLET_TAG。")
    if len(solid_facets) == 0:
        raise RuntimeError("壁面/柱体边界为空，请检查标签。")

    inlet_dofs = fem.locate_dofs_topological((W.sub(0), V), fdim, inlet_facets)
    solid_dofs = fem.locate_dofs_topological((W.sub(0), V), fdim, solid_facets)

    # 入口抛物线：u_x(y)=4 Umax y(1-y)，u_y=0；壁面/柱体无滑移。
    u_in = fem.Function(V)
    umax = cfg.inlet_max_speed
    u_in.interpolate(lambda x: np.vstack((
        4.0 * umax * x[1] * (1.0 - x[1]), np.zeros_like(x[0])
    )))
    u_zero = fem.Function(V)
    u_zero.x.array[:] = 0.0
    bcs = [
        fem.dirichletbc(u_in, inlet_dofs, W.sub(0)),
        fem.dirichletbc(u_zero, solid_dofs, W.sub(0)),
    ]

    # 组装原始 Stokes 系统；出口不施加速度 Dirichlet 条件。
    a_form, L_form = fem.form(a), fem.form(L)
    A = assemble_matrix(a_form, bcs=bcs)
    A.assemble()
    b = assemble_vector(L_form)
    apply_lifting(b, [a_form], [bcs])
    b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
    set_bc(b, bcs)

    # 压力预条件器矩阵：
    # Mp 是压力质量矩阵；
    # Lp 是带出口 pin、但没有乘 sigma^2 的压力 Laplace 矩阵。
    Qp, Mp, Lp, outlet_pressure_dofs = build_pressure_matrices(
        mesh, facet_tags, W
    )
    # ==================================================
    # 压力空间与压力矩阵一致性检查
    # ==================================================

    print("\n========== 压力空间一致性检查 ==========")

    # 主程序压力空间的全局自由度数
    pressure_size = (
        Q.dofmap.index_map.size_global
        * Q.dofmap.index_map_bs
    )

    # 压力预条件器内部压力空间的全局自由度数
    pressure_pc_size = (
        Qp.dofmap.index_map.size_global
        * Qp.dofmap.index_map_bs
    )

    print("主程序压力自由度数：", pressure_size)
    print("预条件器压力自由度数：", pressure_pc_size)

    # 检查两次 collapse 得到的压力空间大小是否一致
    if pressure_size != pressure_pc_size:
        raise RuntimeError(
            "主程序压力空间与预条件器压力空间的自由度数量不一致。"
        )

    # 检查压力矩阵大小
    print("Mp 矩阵大小：", Mp.getSize())
    print("Lp 矩阵大小：", Lp.getSize())

    expected_size = (pressure_size, pressure_size)

    if Mp.getSize() != expected_size:
        raise RuntimeError("Mp 的矩阵尺寸与压力空间不一致。")

    if Lp.getSize() != expected_size:
        raise RuntimeError("Lp 的矩阵尺寸与压力空间不一致。")

    # 检查 pin 编号
    if len(outlet_pressure_dofs) != 1:
        raise RuntimeError("当前算法预期只固定一个出口压力自由度。")

    pin = int(outlet_pressure_dofs[0])

    if pin < 0 or pin >= pressure_size:
        raise RuntimeError("压力 pin 自由度编号超出压力空间范围。")

    print("压力空间、矩阵尺寸、pin 编号检查通过。")
    print("========================================\n")
    gap_ratio = 1.0 - 2.0 * cfg.kappa
    family = method_spec.get("family", "paper")
    alpha = float(method_spec.get("alpha", 1.0))
    constant = float(method_spec.get("constant", 1.0))
    floor = float(method_spec.get("floor", 0.0))
    if family == "paper":
        sigma = gap_ratio / cfg.m
    elif family == "power_law":
        sigma = constant * (gap_ratio ** alpha) / cfg.m
    elif family == "regularized_throat":
        sigma = constant * (max(gap_ratio, floor) ** alpha) / cfg.m
    else:
        raise ValueError(f"未知压力尺度模型: {family}")

    if sigma <= 0:
        raise ValueError(
            "sigma_epsilon 必须大于 0；请检查 kappa 和 m。"
        )

    print("\n========== 论文参数 ==========")
    print(f"m = {cfg.m}; kappa = {cfg.kappa}")
    #print(f"elements_per_pitch = {cfg.elements_per_pitch}")
    print(f"方法：{method_spec.get('method_id', family)}")
    print(f"尺度模型：{family}; alpha={alpha}; constant={constant}; floor={floor}")
    print(f"sigma_eff = {sigma:.6e}")
    print(f"出口压力 pin 自由度数 = {len(outlet_pressure_dofs)}")
    print("==============================")

    # 将混合空间自由度分成速度和压力两个场。
    velocity_is = PETSc.IS().createGeneral(velocity_map, comm=mesh.comm)
    pressure_is = PETSc.IS().createGeneral(pressure_map, comm=mesh.comm)
    
    # ===== 诊断：检查 FieldSplit 的速度、压力索引 =====
    print("\n========== 自由度映射诊断 ==========")

    print("混合空间 W 的总自由度数：", W.dofmap.index_map.size_global
          * W.dofmap.index_map_bs)

    print("速度映射长度：", len(velocity_map))
    print("压力映射长度：", len(pressure_map))  

    print("速度映射最小编号：", int(velocity_map.min()))
    print("速度映射最大编号：", int(velocity_map.max()))

    print("压力映射最小编号：", int(pressure_map.min()))
    print("压力映射最大编号：", int(pressure_map.max()))

    # 检查速度与压力映射是否重复使用了同一个混合空间自由度编号
    overlap = np.intersect1d(velocity_map, pressure_map)
    print("速度/压力映射重叠编号数：", len(overlap))

    # 检查两组索引合起来是否覆盖混合空间的全部自由度编号
    combined = np.concatenate((velocity_map, pressure_map))
    print("合并映射编号总数：", len(combined))
    print("合并映射唯一编号数：", len(np.unique(combined)))

    print("====================================")
    
    # ==================================================
    # FieldSplit 自由度映射自动检查
    # 当前实现针对单 MPI 进程
    # ==================================================

    if mesh.comm.size != 1:
        raise RuntimeError(
            "当前自由度映射检查仅针对单 MPI 进程。"
        )

    total_dofs = (
        W.dofmap.index_map.size_global
        * W.dofmap.index_map_bs
    )

    # 1. 速度和压力映射不能重叠
    if len(overlap) != 0:
        raise RuntimeError(
            f"速度与压力映射存在 {len(overlap)} 个重复编号。"
        )

    # 2. 映射总数必须等于混合空间总自由度数
    if len(combined) != total_dofs:
        raise RuntimeError(
            "速度与压力映射的总长度不等于混合空间自由度数。"
        )

    # 3. 每个混合空间自由度必须恰好出现一次
    if len(np.unique(combined)) != total_dofs:
        raise RuntimeError(
            "速度与压力映射存在重复编号或遗漏编号。"
        )

    # 4. 编号必须覆盖 0 到 total_dofs-1
    expected_indices = np.arange(total_dofs)

    if not np.array_equal(np.sort(combined), expected_indices):
        raise RuntimeError(
            "速度与压力映射没有完整覆盖混合空间自由度编号。"
        )

    print("FieldSplit 自由度映射检查通过。")
    ksp = PETSc.KSP().create(mesh.comm)
    ksp.setOptionsPrefix("paper_final_")
    ksp.setOperators(A)
    ksp.setType(PETSc.KSP.Type.FGMRES)
    ksp.setPCSide(PETSc.PC.Side.RIGHT)
    ksp.setTolerances(rtol=1.0e-8, atol=1.0e-12, max_it=20000)
    ksp.setGMRESRestart(1000)
    pc = ksp.getPC()
    pc.setType(PETSc.PC.Type.FIELDSPLIT)
    pc.setFieldSplitIS(("velocity", velocity_is), ("pressure", pressure_is))
    pc.setFieldSplitType(PETSc.PC.CompositeType.SCHUR)
    pc.setFieldSplitSchurFactType(PETSc.PC.SchurFactType.UPPER)
    pc.setFieldSplitSchurPreType(PETSc.PC.SchurPreType.A11)

    ksp.setUp()

    subksps = pc.getFieldSplitSubKSP()
    if len(subksps) != 2:
        raise RuntimeError(f"预期 2 个 FieldSplit 子 KSP，实际为 {len(subksps)}。")
    ksp_velocity, ksp_pressure = subksps

    # 速度块：PREONLY + BoomerAMG，即每次应用只做一个 AMG V-cycle。
    velocity_prefix = "paper_final_velocity_"
    options = PETSc.Options()
    options[velocity_prefix + "pc_hypre_boomeramg_coarsen_type"] = "HMIS"
    options[velocity_prefix + "pc_hypre_boomeramg_interp_type"] = "ext+i"
    options[velocity_prefix + "pc_hypre_boomeramg_P_max"] = "4"
    options[velocity_prefix + "pc_hypre_boomeramg_max_iter"] = "1"
    options[velocity_prefix + "pc_hypre_boomeramg_tol"] = "0.0"
    ksp_velocity.setOptionsPrefix(velocity_prefix)
    ksp_velocity.setType(PETSc.KSP.Type.PREONLY)
    pcv = ksp_velocity.getPC()
    pcv.setType(PETSc.PC.Type.HYPRE)
    pcv.setHYPREType("boomeramg")
    ksp_velocity.setFromOptions()

    # 压力块：自定义 Python PC，内部将两次 AMG 结果相加。
    pressure_prefix = "paper_final_pressure_"
    pressure_context = PressureInverseSumPC(
        Mp=Mp,
        Lp=Lp,
        pin_dofs=outlet_pressure_dofs,
        sigma=sigma,
        prefix=pressure_prefix,
    )
    ksp_pressure.setOptionsPrefix(pressure_prefix)
    ksp_pressure.setType(PETSc.KSP.Type.PREONLY)
    pcp = ksp_pressure.getPC()
    pcp.setType(PETSc.PC.Type.PYTHON)
    pcp.setPythonContext(pressure_context)
    # 子求解器的类型和预条件器已经全部设置完成。
    # 明确初始化两个子 KSP，避免只打印尚未初始化的配置。
    ksp_velocity.setUp()
    ksp_pressure.setUp()


    # 再检查一次外层 KSP 的配置状态
    ksp.setUp()

    # ==================================================
    # 检查 PETSc 实际压力子 KSP 的矩阵尺寸
    # 必须放在 ksp_pressure 创建和配置之后
    # ==================================================

    print("\n========== PETSc 压力子问题检查 ==========")

    # 1. 获取压力子 KSP 对应的矩阵
    pressure_operators = ksp_pressure.getOperators()

    # 2. 获取压力子问题矩阵
    pressure_operator = pressure_operators[0]

    # 3. 获取矩阵尺寸
    petsc_pressure_size = pressure_operator.getSize()

    print("PETSc 压力子 KSP 矩阵大小：", petsc_pressure_size)
    print("压力质量矩阵 Mp 大小：", Mp.getSize())
    print("压力 Laplace 矩阵 Lp 大小：", Lp.getSize())

    # 4. 检查 PETSc 压力子问题与压力矩阵的尺寸
    if petsc_pressure_size != Mp.getSize():
        raise RuntimeError(
            "PETSc 压力子 KSP 与压力质量矩阵 Mp 的尺寸不一致。"
        )

    if petsc_pressure_size != Lp.getSize():
        raise RuntimeError(
            "PETSc 压力子 KSP 与压力 Laplace 矩阵 Lp 的尺寸不一致。"
        )

    print("PETSc 压力子问题尺寸检查通过。")
    print("========================================\n")

    # 创建解函数
    solution = fem.Function(W)
        
    # ========== 打印实际求解器配置 ==========
    # 这些输出放在计时开始之前，不计入求解时间。

    print("\n========== 速度块实际配置 ==========")
    ksp_velocity.view()

    print("\n========== 压力质量矩阵 AMG 配置 ==========")
    pressure_context.ksp_mass.view()

    print("\n========== 压力 Laplace AMG 配置 ==========")
    pressure_context.ksp_laplacian.view()

    print("\n========== 外层 KSP 实际配置 ==========")
    ksp.view()

    print("\n========== FieldSplit 实际配置 ==========")
    pc.view()

    print("\n========== 压力子 KSP 配置 ==========")
    ksp_pressure.view()

    print("\n========== 压力 Python PC 配置 ==========")
    pcp.view()

    # ========== 只测量线性系统求解耗时 ==========
    solve_start = time.perf_counter()

    ksp.solve(b, solution.x.petsc_vec)

    solve_time = time.perf_counter() - solve_start

    # 求解计时结束后，再同步解向量
    solution.x.scatter_forward()


    iterations = int(ksp.getIterationNumber())
    residual_norm = float(ksp.getResidualNorm())
    converged_reason = int(ksp.getConvergedReason())

    # 独立计算真实残差 A*x-b；不纳入 solve_time。
    true_residual = b.duplicate()
    A.mult(solution.x.petsc_vec, true_residual)
    true_residual.axpy(-1.0, b)
    true_residual_norm = float(true_residual.norm())
    rhs_norm = float(b.norm())
    relative_true_residual = true_residual_norm / rhs_norm if rhs_norm else 0.0

    velocity_dofs = V.dofmap.index_map.size_global * V.dofmap.index_map_bs
    pressure_dofs = Q.dofmap.index_map.size_global * Q.dofmap.index_map_bs
    result = {
        "m": int(cfg.m),
        "kappa": float(cfg.kappa),
        "num_pillars": int(cfg.m * cfg.m),
        "mesh_mode": MESH_MODE,
        "num_throats": int(mesh_stats["num_throats"]),
        "min_throat_layers": int(mesh_stats["min_throat_layers"]),
        "max_throat_layers": int(mesh_stats["max_throat_layers"]),
        "avg_throat_layers": float(mesh_stats["avg_throat_layers"]),
        "mesh_requirement_met": bool(mesh_stats["mesh_requirement_met"]),
        #"elements_per_pitch": int(cfg.elements_per_pitch),
        "velocity_dofs": int(velocity_dofs),
        "pressure_dofs": int(pressure_dofs),
        "matrix_size": int(A.getSize()[0]),
        "matrix_nnz": int(A.getInfo()["nz_used"]),
        "method_id": str(method_spec.get("method_id", family)),
        "method_family": str(family),
        "sigma_alpha": float(alpha),
        "sigma_constant": float(constant),
        "sigma_floor": float(floor),
        "sigma_epsilon": float(sigma),
        "mesh_time_seconds": float(mesh_time),
        "solve_time_seconds": float(solve_time),
        "iterations": iterations,
        "residual_norm": residual_norm,
        "true_residual_norm": true_residual_norm,
        "relative_true_residual": relative_true_residual,
        "converged_reason": converged_reason,
    }

    print("\n========== 论文网格要求检查 ==========")
    print(f"网格模式：{MESH_MODE}")
    print(f"喉道数量：{mesh_stats['num_throats']}")
    print(f"最少单元层数：{mesh_stats['min_throat_layers']}")
    print(f"最多单元层数：{mesh_stats['max_throat_layers']}")
    print(f"平均单元层数：{mesh_stats['avg_throat_layers']:.2f}")
    print("论文网格要求：喉道至少 3–4 层单元")
    print("本程序采用的检查标准：至少 4 层")

    if mesh_stats["mesh_requirement_met"]:
        print("检查结论：满足本程序采用的网格分辨率标准。")
    else:
        print("检查结论：未满足本程序采用的网格分辨率标准，请检查网格。")

    print("======================================")
    
    print("\n========== 求解结果 ==========")
    for key, value in result.items():
        print(f"{key}: {value}")
    print("==============================")
    if converged_reason <= 0:
        print("警告：FGMRES 未正常收敛。本次结果不能视为成功求解。")
    elif relative_true_residual > 1.0e-8:
        print("警告：真实相对残差高于 1e-8，请检查矩阵/预条件器设置。")

    if result_csv:
        _append_csv(result, filename=result_csv)
        print(f"结果已追加到 {result_csv}")

    # 释放 PETSc 对象。solution 与 mesh 返回给调用者，故不销毁。
    true_residual.destroy()
    ksp.destroy()
    A.destroy()
    b.destroy()
    Mp.destroy()
    Lp.destroy()
    velocity_is.destroy()
    pressure_is.destroy()
    return solution, result, mesh


if __name__ == "__main__":
    cfg = Config()
    solve_stokes_paper(cfg)
