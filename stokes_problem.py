"""积木 D：定义 Taylor-Hood 速度-压力空间和 Stokes 弱形式。

独立测试：python stokes_problem.py
这个文件负责“方程长什么样”，不负责网格怎么创建，也不负责求解。
"""
import basix.ufl
import numpy as np
import ufl
from dolfinx import default_real_type, default_scalar_type, fem

from config import Config
from mesh_builder import build_mesh


def build_spaces(mesh):
    """创建 Taylor-Hood P2-P1 有限元空间。

    速度每个分量用二次多项式；压力用一次多项式。
    返回混合空间 W。
    """
    cell_name = mesh.topology.cell_name()
    dimension = mesh.geometry.dim

    # P2 是二维向量空间：shape=(2,) 表示速度有 x、y 两个分量。
    velocity_element = basix.ufl.element(
        "Lagrange", cell_name, 2,
        shape=(dimension,), dtype=default_real_type
    )
    # P1 是标量空间，用来近似压力。
    pressure_element = basix.ufl.element(
        "Lagrange", cell_name, 1, dtype=default_real_type
    )

    # 将速度和压力放进同一个混合有限元空间。
    mixed_element = basix.ufl.mixed_element(
        [velocity_element, pressure_element]
    )
    W = fem.functionspace(mesh, mixed_element)
    return W


def build_weak_form(mesh, W, cfg: Config):
    """构造 Stokes 双线性形式 a 和线性形式 L。"""
    # TrialFunction 是待求解的离散未知量；TestFunction 用来测试弱方程。
    trial = ufl.TrialFunction(W) # 就是未知函数（连续）的近似函数（离散、未知待求解）
    test = ufl.TestFunction(W)

    # 混合未知量分别拆成速度 u 和压力 p；测试函数拆成 v 和 q。
    u, p = ufl.split(trial)
    v, q = ufl.split(test)

    dx = ufl.Measure("dx", domain=mesh)
    viscosity = cfg.viscosity

    # 数学式：mu*(grad(u),grad(v)) - p*div(v) - q*div(u)
    # 对整个流体区域积分。不可压缩方程的符号取负号，不改变 div(u)=0。
    a = (
        viscosity * ufl.inner(ufl.grad(u), ufl.grad(v)) * dx
        - p * ufl.div(v) * dx
        - q * ufl.div(u) * dx
    )

    # 本入门模型体力 f=0。Constant 是定义在网格上的常量向量。
    # 若以后加入体力，可把这个零向量换成实际的 (fx, fy)。
    force = fem.Constant(
        mesh, np.zeros(mesh.geometry.dim, dtype=default_scalar_type)
    )
    L = ufl.inner(force, v) * dx

    return a, L


if __name__ == "__main__":
    cfg = Config()
    mesh, _facet_tags = build_mesh(cfg)
    W = build_spaces(mesh)
    a, L = build_weak_form(mesh, W, cfg)
    print("有限元空间与弱形式创建成功")
    print("空间：Taylor-Hood P2-P1 混合空间")
    print("弱形式 a 与右端形式 L 已创建（此模块尚未组装矩阵或求解）。")
