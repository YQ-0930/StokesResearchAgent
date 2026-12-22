
"""积木 2：论文压力预条件器。

实现：
    S_hat^{-1} ≈ Mp^{-1} + sigma^{-2} Lp^{-1}

方法：
    1. 组装压力质量矩阵 Mp。
    2. 组装带出口单自由度 Dirichlet pin 的压力 Laplace 矩阵 Lp。
    3. 构造 sigma^2 * Lp，并保持 pin 位置的单位对角元。
    4. 分别用一次 BoomerAMG V-cycle 近似求解两个系统。
    5. 将两个近似逆作用相加。

适用范围：
    当前项目使用单 MPI 进程。
"""

import numpy as np
import ufl

from petsc4py import PETSc
from dolfinx import fem
from dolfinx.fem.petsc import assemble_matrix

from geometry import OUTLET_TAG


def build_pressure_matrices(mesh, facet_tags, W):
    """构造 Mp、带出口 pin 的 Lp，并返回 pin 自由度。"""

    # 从混合空间中提取独立压力空间。
    Q, _ = W.sub(1).collapse()

    p = ufl.TrialFunction(Q)
    q = ufl.TestFunction(Q)
    dx = ufl.Measure("dx", domain=mesh)

    # --------------------------------------------------
    # A. 压力质量矩阵 Mp
    # --------------------------------------------------
    mass_form = fem.form(ufl.inner(p, q) * dx)

    Mp = assemble_matrix(mass_form)
    Mp.assemble()

    # --------------------------------------------------
    # B. 压力 Laplace 矩阵 Lp
    # --------------------------------------------------
    laplace_form = fem.form(
        ufl.inner(ufl.grad(p), ufl.grad(q)) * dx
    )

    fdim = mesh.topology.dim - 1
    outlet_facets = facet_tags.find(OUTLET_TAG)

    if len(outlet_facets) == 0:
        raise RuntimeError(
            "没有找到出口边界，请检查 geometry.py 中的 OUTLET_TAG。"
        )

    outlet_dofs = fem.locate_dofs_topological(
        Q, fdim, outlet_facets
    )

    if len(outlet_dofs) == 0:
        raise RuntimeError("出口边界上没有找到压力自由度。")

    # 只允许选择本进程拥有的自由度。
    # 单 MPI 进程下，拥有的自由度数量可由 index_map.size_local 获取。
    owned_size = (
        Q.dofmap.index_map.size_local
        * Q.dofmap.index_map_bs
    )

    owned_outlet_dofs = np.asarray(
        outlet_dofs[outlet_dofs < owned_size],
        dtype=np.int32,
    )

    if len(owned_outlet_dofs) == 0:
        raise RuntimeError(
            "出口上没有找到本进程拥有的压力自由度，"
            "不能安全地设置 pin。"
        )

    # 只固定一个出口压力自由度。
    pin_dofs = np.asarray(
        [owned_outlet_dofs[0]],
        dtype=np.int32,
    )

    bc_pin = fem.dirichletbc(
        PETSc.ScalarType(0.0),
        pin_dofs,
        Q,
    )

    # 在有限元矩阵组装时施加齐次 Dirichlet pin。
    Lp = assemble_matrix(
        laplace_form,
        bcs=[bc_pin],
    )
    Lp.assemble()
    
    # 诊断：检查 pin 对应的矩阵行和列
    pin = int(pin_dofs[0])

    row_cols, row_vals = Lp.getRow(pin)
    row_mask = np.abs(row_vals) > 1.0e-12

    # 诊断：检查 pin 对应的矩阵行
    pin = int(pin_dofs[0])

    row_cols, row_vals = Lp.getRow(pin)

    row_mask = np.abs(row_vals) > 1.0e-12

    print("\n========== 原始 Lp 的 pin 检查 ==========")
    print("pin =", pin)
    print("pin 行非零列 =", row_cols[row_mask])
    print("pin 行非零值 =", row_vals[row_mask])

    # Dirichlet pin 对应的行应该只有一个非零元素：
    # Lp[pin, pin] = 1
    if len(row_cols[row_mask]) != 1:
        raise RuntimeError("Lp 的 pin 行不是预期的单位行。")

    if int(row_cols[row_mask][0]) != pin:
        raise RuntimeError("Lp 的 pin 行非零元素不在对角位置。")

    if not np.isclose(row_vals[row_mask][0], 1.0):
        raise RuntimeError("Lp 的 pin 对角元不等于 1。")

    print("pin 行检查通过。")
    print("========================================\n")

    return Q, Mp, Lp, pin_dofs


def _set_boomeramg_options(prefix):
    """设置 BoomerAMG 参数。"""

    options = PETSc.Options()

    options[prefix + "pc_hypre_boomeramg_coarsen_type"] = "HMIS"
    options[prefix + "pc_hypre_boomeramg_interp_type"] = "ext+i"
    options[prefix + "pc_hypre_boomeramg_P_max"] = "4"

    # 每次 PC 应用只执行一次 AMG V-cycle。
    options[prefix + "pc_hypre_boomeramg_max_iter"] = "1"
    options[prefix + "pc_hypre_boomeramg_tol"] = "0.0"


def make_boomeramg_ksp(matrix, prefix):
    """创建 PREONLY + BoomerAMG 近似求解器。"""

    _set_boomeramg_options(prefix)

    ksp = PETSc.KSP().create(matrix.getComm())
    ksp.setOptionsPrefix(prefix)
    ksp.setOperators(matrix)
    ksp.setType(PETSc.KSP.Type.PREONLY)

    pc = ksp.getPC()
    pc.setType(PETSc.PC.Type.HYPRE)
    pc.setHYPREType("boomeramg")

    ksp.setFromOptions()
    ksp.setUp()

    return ksp


class PressureInverseSumPC:
    """压力逆作用之和。

    计算：
        z1 ≈ Mp^(-1) r
        z2 ≈ (sigma^2 Lp)^(-1) r
        z  = -(z1 + z2)

    负号暂时保留原实现的约定；需要结合外层 Schur 块符号验证。
    """

    def __init__(
        self,
        Mp,
        Lp,
        pin_dofs,
        sigma,
        prefix="paper_pressure_",
    ):
        if sigma <= 0:
            raise ValueError("sigma 必须大于 0。")

        self.sigma = float(sigma)
        self.pin_dofs = np.asarray(pin_dofs, dtype=np.int32)

        # --------------------------------------------------
        # 分支 1：质量矩阵 Mp
        # --------------------------------------------------
        self.ksp_mass = make_boomeramg_ksp(
            Mp,
            prefix + "mass_",
        )

        # --------------------------------------------------
        # 分支 2：构造缩放后的压力 Laplace 矩阵
        #         Lp_scaled = sigma^2 * Lp
        #
        # 关键：这里让 BoomerAMG 直接作用于缩放矩阵，
        # 而不是对原始 Lp 做 AMG 后再缩放输出。
        # --------------------------------------------------
        self.Lp_scaled = Lp.copy()
        self.Lp_scaled.scale(self.sigma ** 2)

        # 原始 Lp 的 pin 对角元是 1。
        # 缩放后它会变成 sigma^2，因此必须恢复为 1，
        # 同时 pin 行、列的其他元素仍然为 0。
        for dof in self.pin_dofs:
            self.Lp_scaled.setValue(
                int(dof),
                int(dof),
                PETSc.ScalarType(1.0),
                addv=PETSc.InsertMode.INSERT_VALUES,
            )

        self.Lp_scaled.assemble()

        # 使用缩放后的矩阵建立一次 BoomerAMG V-cycle。
        self.ksp_laplacian = make_boomeramg_ksp(
            self.Lp_scaled,
            prefix + "laplacian_",
        )

        # --------------------------------------------------
        # 工作向量
        # --------------------------------------------------
        self.z_mass = Mp.createVecRight()
        self.z_laplacian = self.Lp_scaled.createVecRight()
        self.rhs_laplacian = self.Lp_scaled.createVecRight()

        # 当前只支持单 MPI 进程。
        local_size = self.rhs_laplacian.getLocalSize()

        if np.any(self.pin_dofs < 0) or np.any(
            self.pin_dofs >= local_size
        ):
            raise RuntimeError(
                f"pin_dofs={self.pin_dofs.tolist()} 超出压力向量"
                f"的本地拥有范围 [0, {local_size})。"
            )

        self.pin_local = self.pin_dofs.copy()

        print("\n========== 压力 pin 检查 ==========", flush=True)
        print(f"压力向量本地长度：{local_size}", flush=True)
        print(f"pin_dofs：{self.pin_dofs}", flush=True)
        print(f"pin_local：{self.pin_local}", flush=True)
        print(f"sigma：{self.sigma:.8e}", flush=True)
        print(f"sigma^2：{self.sigma**2:.8e}", flush=True)
        print(f"sigma^(-2)：{1.0 / self.sigma**2:.8e}", flush=True)

        # 检查缩放后 Lp_scaled 的 pin 对角元。
        # pin 对角元预期保持为 1。
        for dof in self.pin_dofs:
            diagonal = self.Lp_scaled.getValue(
                int(dof), int(dof)
            )
            print(
                f"缩放后 pin 对角元：{diagonal:.8e} "
                f"（预期为 1）",
                flush=True,
            )

        print("==================================\n", flush=True)

    def apply(self, pc, x, y):
        """应用压力预条件器，将结果写入 y。"""

        # 分支 1：近似求解 Mp z1 = x。
        self.ksp_mass.solve(x, self.z_mass)

        # 分支 2：
        # 使用缩放后的压力 Laplace 矩阵求解：
        #
        # (sigma^2 * Lp) z2 = x
        #
        # 因此：
        # z2 ≈ sigma^(-2) * Lp^(-1) * x
        #
        # sigma^(-2) 已经包含在缩放矩阵中，
        # 最后合并时不需要再次乘系数。
        x.copy(self.rhs_laplacian)

        # pin 对应的齐次 Dirichlet 右端项必须为零。
        if len(self.pin_local) > 0:
            self.rhs_laplacian.array[self.pin_local] = 0.0

        self.ksp_laplacian.solve(
            self.rhs_laplacian,
            self.z_laplacian,
        )

        # 显式保证 Laplace 分支的 pin 解值为零。
        if len(self.pin_local) > 0:
            self.z_laplacian.array[self.pin_local] = 0.0

        # 两个近似逆作用直接相加。
        # sigma^(-2) 已经通过 Lp_scaled = sigma^2 * Lp
        # 融入 Laplace 分支，不要在这里再乘一次。
        y.set(0.0)
        y.axpy(-1.0, self.z_mass)
        y.axpy(-1.0, self.z_laplacian)

    def destroy(self, pc=None):
        """释放创建的 PETSc 对象。"""

        objects = (
            self.ksp_mass,
            self.ksp_laplacian,
            self.z_mass,
            self.z_laplacian,
            self.rhs_laplacian,
            self.Lp_scaled,
        )

        for obj in objects:
            try:
                obj.destroy()
            except Exception:
                pass
