"""积木 A：参数配置。

这个文件只使用 Python 自带功能，不需要 Gmsh 或 DOLFINx。
运行：python config.py
"""
from dataclasses import dataclass


@dataclass
class Config:
    """保存一次模拟需要的参数。初学时只改这里的数值。"""
    m: int = 16                    # 每个方向的圆柱数量；总数是 m*m
    kappa: float = 0.49           # 圆柱半径比例：radius = kappa / m
    viscosity: float = 1.0        # 动力黏度 mu
    inlet_max_speed: float = 1.0  # 入口抛物线的最大速度
    gmsh_verbose: bool = False    # True 时显示 Gmsh 网格信息
    output_csv: str = "results.csv"

    @property
    def pitch(self) -> float:
        """周期单元宽度。单位正方形中 pitch = 1/m。"""
        return 1.0 / self.m

    @property
    def radius(self) -> float:
        """圆柱半径。"""
        return self.kappa / self.m

    def validate(self) -> None:
        """在启动昂贵的网格/求解工作前检查参数。"""
        if self.m < 1:
            raise ValueError("m 必须至少为 1")
        if not (0.0 < self.kappa < 0.5):
            raise ValueError("kappa 必须在 0 和 0.5 之间，避免圆柱碰到相邻单元边界")
        if self.viscosity <= 0:
            raise ValueError("viscosity 必须大于 0")# 防止不符合黏性流体模型


if __name__ == "__main__":
    cfg = Config()
    cfg.validate()
    print("参数检查通过！")
    print(f"圆柱数量：{cfg.m} x {cfg.m} = {cfg.m * cfg.m}")
    print(f"周期长度 pitch = {cfg.pitch:.6f}")
    print(f"圆柱半径 radius = {cfg.radius:.6f}")
