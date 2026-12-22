"""Check the numerical software stack before starting expensive runs."""
import importlib
import sys

modules = ["dolfinx", "petsc4py", "gmsh", "basix", "ufl", "mpi4py", "numpy", "openai", "matplotlib", "reportlab"]
failed = []
for name in modules:
    try:
        mod = importlib.import_module(name)
        print(f"[OK] {name}: {getattr(mod, '__version__', 'available')}")
    except Exception as exc:
        print(f"[MISSING] {name}: {exc}")
        failed.append(name)
if failed:
    print("\n缺少模块：", ", ".join(failed))
    sys.exit(1)
from petsc4py import PETSc
print("PETSc version:", PETSc.Sys.getVersion())
print("MPI size:", PETSc.COMM_WORLD.getSize())
if PETSc.COMM_WORLD.getSize() != 1:
    print("注意：当前 mesh_builder 仅支持单 MPI 进程。")
try:
    from dolfinx import __version__ as dx_version
    print("DOLFINx:", dx_version)
except Exception:
    pass
print("环境检查完成。")
