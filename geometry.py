"""积木 B：用 Gmsh 创建流体几何并给边界贴标签。

这个模块只负责“形状和标签”，不负责解 Stokes 方程。
独立测试：python geometry.py

当前版本的假设：流体外框是 [0, 1] x [0, 1]，圆柱在每个小方格中心。
以后可以替换 build_geometry()，但要保持返回接口相同。
"""
from dataclasses import dataclass
import numpy as np
import gmsh

from config import Config

# 标签数字是我们自己约定的“名字”，数字本身没有物理含义。
FLUID_TAG = 10
INLET_TAG = 1
OUTLET_TAG = 2
WALL_TAG = 3
PILLAR_TAG = 4


@dataclass
class GeometryInfo:
    """记录几何面和边界标签，供网格模块使用。"""
    fluid_surface_tags: list[int]
    inlet_curve_tags: list[int]
    outlet_curve_tags: list[int]
    wall_curve_tags: list[int]
    pillar_curve_tags: list[int]


def build_geometry(cfg: Config) -> GeometryInfo:
    """建立矩形减去圆盘，并创建 Gmsh Physical Groups。

    注意：调用者应先 gmsh.initialize()，结束后调用 gmsh.finalize()。
    """
    cfg.validate()
    gmsh.model.add("stokes_pillars")

    # 1. 创建单位正方形。参数依次是 x0, y0, z0, 宽度, 高度。
    rectangle = gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, 1.0, 1.0) # 编号为1

    # 2. 在每个周期小方格的中心创建一个圆盘。
    disks = []
    for i in range(cfg.m):
        for j in range(cfg.m):
            x_center = (i + 0.5) * cfg.pitch
            y_center = (j + 0.5) * cfg.pitch
            disk = gmsh.model.occ.addDisk(
                x_center, y_center, 0.0, cfg.radius, cfg.radius
            ) # 编号从2开始，是圆盘的编号
            disks.append((2, disk))  # 2 表示二维面

    # 3. 布尔差集：正方形 - 所有圆盘 = 流体区域。
    fluid_entities, _removed_entities = gmsh.model.occ.cut(
        [(2, rectangle)], disks,
        removeObject=True,
        removeTool=True,
    ) # 生成全新二维面，只返回新二维面的编号，边界也有新的各自编号知识不储存在这个变量里（在内存里暂不显示）；自动识别维数存到元组中
    gmsh.model.occ.synchronize()

    # 从布尔差集结果中取出二维流体面编号。
    fluid_surfaces = [tag for dim, tag in fluid_entities if dim == 2]
    if not fluid_surfaces:
        raise RuntimeError("没有找到流体面。请检查圆柱半径和几何参数。")

    # 4. 找到流体区域的所有边界曲线。
    boundary_entities = gmsh.model.getBoundary(
        [(2, tag) for tag in fluid_surfaces],
        oriented=False,
        recursive=False,
    ) # 自动识别维数存到元组中；获取之前的边界编号
    curves = sorted({tag for dim, tag in boundary_entities if dim == 1})

    inlet, outlet, walls, pillars = [], [], [], []
    tolerance = 1.0e-6
    
    # 通过每条边的包围盒判断它是入口、出口、上下壁面还是圆柱边界。
    # 矩形的左边 x=0 是入口，右边 x=1 是出口。
    # y=0 和 y=1 是上下壁面；其余边界属于圆柱。
    for curve_tag in curves:
        xmin, ymin, _zmin, xmax, ymax, _zmax = gmsh.model.getBoundingBox(1, curve_tag)

        if abs(xmin) < tolerance and abs(xmax) < tolerance:
            inlet.append(curve_tag)
        elif abs(xmin - 1.0) < tolerance and abs(xmax - 1.0) < tolerance:
            outlet.append(curve_tag)
        elif abs(ymin) < tolerance and abs(ymax) < tolerance:
            walls.append(curve_tag)
        elif abs(ymin - 1.0) < tolerance and abs(ymax - 1.0) < tolerance:
            walls.append(curve_tag)
        else:
            pillars.append(curve_tag)

    # 如果边界识别失败，就尽早报错，而不是带着错误标签继续计算。
    if not inlet or not outlet or len(walls) < 2 or not pillars:
        raise RuntimeError(
            "边界识别不完整："
            f"入口={len(inlet)}, 出口={len(outlet)}, "
            f"壁面={len(walls)}, 柱体边界={len(pillars)}。"
        )

    # 5. 把几何对象分组。DOLFINx 会在读入网格时读取这些标签。
    gmsh.model.addPhysicalGroup(2, fluid_surfaces, FLUID_TAG)
    gmsh.model.setPhysicalName(2, FLUID_TAG, "Fluid")

    gmsh.model.addPhysicalGroup(1, inlet, INLET_TAG)
    gmsh.model.setPhysicalName(1, INLET_TAG, "Inlet")

    gmsh.model.addPhysicalGroup(1, outlet, OUTLET_TAG)
    gmsh.model.setPhysicalName(1, OUTLET_TAG, "Outlet")

    gmsh.model.addPhysicalGroup(1, walls, WALL_TAG)
    gmsh.model.setPhysicalName(1, WALL_TAG, "Walls")

    gmsh.model.addPhysicalGroup(1, pillars, PILLAR_TAG)
    gmsh.model.setPhysicalName(1, PILLAR_TAG, "Pillars")

    return GeometryInfo(
        fluid_surface_tags=fluid_surfaces,
        inlet_curve_tags=inlet,
        outlet_curve_tags=outlet,
        wall_curve_tags=walls,
        pillar_curve_tags=pillars,
    )


def print_geometry_report(info: GeometryInfo) -> None:
    """用普通文字报告几何对象数量，方便初学者检查。"""
    print("几何创建成功")
    print(f"流体面数量：{len(info.fluid_surface_tags)}")
    print(f"入口曲线数量：{len(info.inlet_curve_tags)}")
    print(f"出口曲线数量：{len(info.outlet_curve_tags)}")
    print(f"壁面曲线数量：{len(info.wall_curve_tags)}")
    print(f"柱体边界曲线数量：{len(info.pillar_curve_tags)}")


if __name__ == "__main__":
    cfg = Config()
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 1 if cfg.gmsh_verbose else 0)
        info = build_geometry(cfg)
        print_geometry_report(info)
    finally:
        gmsh.finalize()
