"""积木 C：生成 Gmsh 网格，并转换为 DOLFINx 网格。

支持两种网格模式，用于公平 A/B 对照：
1. uniform：全域统一目标尺寸 h = gap_width / 4；
2. distance_threshold：支柱附近使用 Distance + Threshold 局部加密。

两种模式均保留 geometry.py 的几何和物理边界标签，
并返回 (mesh, facet_tags)，不改变后续求解器的调用接口。

切换方式：
    build_mesh(cfg, mesh_mode="uniform")
    build_mesh(cfg, mesh_mode="distance_threshold")

独立测试：python mesh_builder_ab.py
"""

import gmsh
import math
from mpi4py import MPI
from dolfinx.io import gmsh as gmshio

from config import Config
from geometry import build_geometry


# 独立运行本文件时，在这里选择对照组：
# "uniform" 或 "distance_threshold"
MESH_MODE = "distance_threshold"

def count_layers_on_segment(pA, pB, triangles, node_coordinates):
    """计算一条截线穿过多少个三角形单元。"""

    def barycentric(point, tri):
        x, y = point
        (x1, y1), (x2, y2), (x3, y3) = tri

        den = (
            (y2-y3)*(x1-x3)
            + (x3-x2)*(y1-y3)
        )

        l1 = (
            (y2-y3)*(x-x3)
            + (x3-x2)*(y-y3)
        ) / den

        l2 = (
            (y3-y1)*(x-x3)
            + (x1-x3)*(y-y3)
        ) / den

        return (l1, l2, 1-l1-l2)

    intervals = []

    for tri_nodes in triangles:
        tri = [node_coordinates[int(n)] for n in tri_nodes]

        a = barycentric(pA, tri)
        b = barycentric(pB, tri)

        low, high = 0.0, 1.0

        for la, lb in zip(a, b):
            d = lb-la

            if abs(d) < 1e-14:
                if la < -1e-10:
                    high = -1.0
                    break
            elif d > 0:
                low = max(low, (-1e-10-la)/d)
            else:
                high = min(high, (-1e-10-la)/d)

        low = max(low, 0.0)
        high = min(high, 1.0)

        if high-low > 1e-9:
            intervals.append((low, high))

    return len(intervals)

def build_mesh(cfg: Config, mesh_mode: str = "distance_threshold"):
    """生成网格，返回 (mesh, facet_tags)。"""

    cfg.validate()

    if mesh_mode not in ("uniform", "distance_threshold"):
        raise ValueError(
            "mesh_mode 必须是 'uniform' 或 'distance_threshold'。"
        )

    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError(
            "本项目当前使用单进程运行，请用普通 python 启动，不要用 mpirun。"
        )

    pitch = 1.0 / cfg.m
    gap_width = (1.0 - 2.0 * cfg.kappa) / cfg.m
    if gap_width <= 0.0:
        raise ValueError("喉道宽度必须大于 0，请检查 cfg.kappa。")

    # 两组使用相同的喉道目标尺寸：目标尺寸约为喉道宽度的 1/4。
    # 注意：目标尺寸不等于实际网格层数，生成后仍需检查实际网格。
    h_min = gap_width / 4.0
    h_far = pitch / 1.5

    if h_min > h_far:
        h_far = h_min

    print("\n========== 网格对照设置 ==========")
    print(f"网格模式：{mesh_mode}")
    print(f"m：{cfg.m}，kappa：{cfg.kappa}")
    print(f"pitch：{pitch:.8e}")
    print(f"gap_width：{gap_width:.8e}")
    print(f"喉道目标尺寸 h_min：{h_min:.8e}")
    print(f"局部加密远场尺寸 h_far：{h_far:.8e}")

    gmsh.initialize()
    try:
        gmsh.option.setNumber(
            "General.Terminal", 1 if cfg.gmsh_verbose else 0
        )

        # 几何和物理边界标签仍由原来的 geometry.py 创建。
        geometry_info = build_geometry(cfg)
        pillar_curves = list(geometry_info.pillar_curve_tags)

        # 关闭 Gmsh 默认的点、曲率和边界尺寸传播，
        # 避免它们干扰我们指定的两种网格策略。
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)

        if mesh_mode == "uniform":
            # A组：全域统一尺寸。
            # 统一尺寸取 gap/4，避免用过粗的全局网格作不公平比较。
            uniform_h = h_min
            gmsh.option.setNumber(
                "Mesh.CharacteristicLengthMin", uniform_h
            )
            gmsh.option.setNumber(
                "Mesh.CharacteristicLengthMax", uniform_h
            )
            print(f"全域统一目标尺寸：{uniform_h:.8e}")

        else:
            # B组：保留原有 Distance + Threshold 局部加密策略。
            if not pillar_curves:
                raise RuntimeError(
                    "没有取得支柱边界曲线编号，无法设置局部加密；"
                    "请检查 geometry.py 中的 pillar_curve_tags。"
                )

            gmsh.option.setNumber(
                "Mesh.CharacteristicLengthMin", h_min
            )
            gmsh.option.setNumber(
                "Mesh.CharacteristicLengthMax", h_far
            )

            distance_field = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(
                distance_field, "CurvesList", pillar_curves
            )
            gmsh.model.mesh.field.setNumber(
                distance_field, "Sampling", 100
            )

            threshold_field = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(
                threshold_field, "InField", distance_field
            )
            gmsh.model.mesh.field.setNumber(
                threshold_field, "SizeMin", h_min
            )
            gmsh.model.mesh.field.setNumber(
                threshold_field, "SizeMax", h_far
            )
            gmsh.model.mesh.field.setNumber(
                threshold_field, "DistMin", 0.5 * gap_width
            )
            gmsh.model.mesh.field.setNumber(
                threshold_field, "DistMax", 1.5 * gap_width
            )
            gmsh.model.mesh.field.setAsBackgroundMesh(threshold_field)

        # 生成二维三角形网格。
        gmsh.model.mesh.generate(2)

        # 统计三节点线性三角形数量（Gmsh element type 2）。
        element_types, element_tags, _ = gmsh.model.mesh.getElements(2)
        triangle_count = sum(
            len(tags)
            for element_type, tags in zip(element_types, element_tags)
            if element_type == 2
        )
        # ===== 统计实际网格节点数量和三角形边长 =====

        # 获取 Gmsh 全部节点
        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()

        # 建立：节点编号 -> (x, y) 坐标
        node_coordinates = {
            int(tag): (
                float(node_coords[3 * i]),
                float(node_coords[3 * i + 1])
            )
            for i, tag in enumerate(node_tags)
        }

        # 获取所有二维单元
        element_types, element_tags, element_node_tags = (
            gmsh.model.mesh.getElements(2)
        )

        edge_lengths = []

        # Gmsh element type 2 表示三节点线性三角形
        for element_type, connectivity in zip(
            element_types, element_node_tags
        ):
            if element_type != 2:
                continue

            # 每三个节点组成一个三角形
            for i in range(0, len(connectivity), 3):
                n1, n2, n3 = map(int, connectivity[i:i + 3])

                p1 = node_coordinates[n1]
                p2 = node_coordinates[n2]
                p3 = node_coordinates[n3]

                # 统计三条边的长度
                edges = [(p1, p2), (p2, p3), (p3, p1)]

                for a, b in edges:
                    length = math.hypot(
                        a[0] - b[0],
                        a[1] - b[1]
                    )
                    edge_lengths.append(length)

        print(f"Gmsh 节点数量：{len(node_tags)}")

        if edge_lengths:
            print(f"最短三角形边长：{min(edge_lengths):.8e}")
            print(f"最长三角形边长：{max(edge_lengths):.8e}")
            print(
                f"平均三角形边长："
                f"{sum(edge_lengths) / len(edge_lengths):.8e}"
            )

        # ============================================
        
        # ===== 检查所有相邻圆柱之间的喉道层数 =====

        triangles = []

        for element_type, connectivity in zip(
            element_types, element_node_tags
        ):
            if element_type == 2:
                for i in range(0, len(connectivity), 3):
                    triangles.append(
                        connectivity[i:i+3]
                    )

        results = []

        radius = cfg.kappa / cfg.m
        pitch = 1.0 / cfg.m

        # 检查水平方向相邻圆柱之间的喉道
        delta = 1e-7 * pitch

        for i in range(cfg.m-1):
            for j in range(cfg.m):

                # 两个相邻圆柱圆心连线的 y 坐标
                yc = (j+0.5)*pitch

                # 左侧圆柱表面
                x_left = (i+0.5)*pitch + radius + delta

                # 右侧圆柱表面
                x_right = (i+1.5)*pitch - radius - delta

                # 沿两个圆柱圆心连线检查喉道
                pA = (x_left, yc)
                pB = (x_right, yc)

                layers = count_layers_on_segment(
                    pA, pB, triangles, node_coordinates
                )

                results.append(layers)

        # 检查竖直方向相邻圆柱之间的喉道
        for i in range(cfg.m):
            for j in range(cfg.m-1):

                # 两个相邻圆柱圆心连线的 x 坐标
                xc = (i+0.5)*pitch

                # 下方圆柱表面
                y_lower = (j+0.5)*pitch + radius + delta

                # 上方圆柱表面
                y_upper = (j+1.5)*pitch - radius - delta

                # 沿两个圆柱圆心连线检查喉道
                pA = (xc, y_lower)
                pB = (xc, y_upper)

                layers = count_layers_on_segment(
                    pA, pB, triangles, node_coordinates
                )

                results.append(layers)

        mesh_stats = {
            "num_throats": len(results),
            "min_throat_layers": min(results),
            "max_throat_layers": max(results),
            "avg_throat_layers": sum(results) / len(results),
            "mesh_requirement_met": min(results) >= 3,
        }

        print("\n========== 喉道分辨率检查 ==========")
        print(f"检查喉道数量：{len(results)}")
        print(f"最少单元层数：{min(results)}")
        print(f"最多单元层数：{max(results)}")
        print(f"平均单元层数：{sum(results)/len(results):.2f}")

        if min(results) >= 4:
            print("检查结果：所有喉道均达到至少4层。")
        elif min(results) >= 3:
            print("检查结果：所有喉道均达到至少3层，但部分不足4层。")
        else:
            print("检查结果：存在不足3层的喉道，需要进一步加密。")

        print("====================================\n")

        print("\n========== Gmsh 网格统计 ==========")
        print(f"网格模式：{mesh_mode}")
        print(f"二维三角形单元数量：{triangle_count}")
        print(f"喉道宽度：{gap_width:.8e}")
        print(f"喉道目标尺寸：{h_min:.8e}")
        if mesh_mode == "uniform":
            print("目标网格尺寸：全域统一")
        else:
            print(f"远场目标尺寸：{h_far:.8e}")
            print(f"DistMin：{0.5 * gap_width:.8e}")
            print(f"DistMax：{1.5 * gap_width:.8e}")
        print("提醒：目标尺寸不能代替实际喉道单元层数检查。")
        print("===================================\n")

        mesh_data = gmshio.model_to_mesh(
            gmsh.model, MPI.COMM_WORLD, rank=0, gdim=2
        )

        if mesh_data.facet_tags is None:
            raise RuntimeError(
                "网格中没有边界标签，请检查 Gmsh Physical Groups。"
            )

        return mesh_data.mesh, mesh_data.facet_tags, mesh_stats

    finally:
        gmsh.finalize()


if __name__ == "__main__":
    cfg = Config()
    mesh, facet_tags, mesh_stats = build_mesh(
        cfg, mesh_mode=MESH_MODE
    )

    print("网格导入成功")
    print(f"本地网格坐标数量：{mesh.geometry.x.shape[0]}")
    print(
        "本地单元数量："
        f"{mesh.topology.index_map(mesh.topology.dim).size_local}"
    )
    print(f"边界标签中的实体数量：{len(facet_tags.indices)}")
    print("提示：当前项目先使用单进程运行。")
