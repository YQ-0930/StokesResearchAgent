import time
import numpy as np
from scipy.sparse.linalg import LinearOperator, svds


def estimate_condition_number(A, pc=None, use_preconditioner=False):
    """
    估计二范数条件数：
      use_preconditioner=False: cond_2(A)
      use_preconditioner=True : cond_2(A M^{-1})

    使用最大、最小奇异值之比，而不是特征值之比。
    """

    start = time.perf_counter()
    n, m = A.getSize()

    if n != m:
        raise ValueError("当前条件数估计要求矩阵是方阵。")

    x = A.createVecRight()
    y = A.createVecLeft()
    z = A.createVecRight()
    w = A.createVecRight()

    def matvec(v):
        x.array[:] = v

        if use_preconditioner:
            # z = M^{-1} x
            pc.apply(x, z)
        else:
            z.array[:] = x.array

        # y = A z
        A.mult(z, y)
        return y.array.copy()

    def rmatvec(v):
        y.array[:] = v

        # z = A^T y
        A.multTranspose(y, z)

        if use_preconditioner:
            # w = M^{-T} z
            pc.applyTranspose(z, w)
            return w.array.copy()

        return z.array.copy()

    operator = LinearOperator(
        shape=(n, n),
        matvec=matvec,
        rmatvec=rmatvec,
        dtype=np.float64
    )

    try:
        # 最大奇异值
        s_max = svds(
            operator, k=1, which="LM",
            return_singular_vectors=False,
            tol=1.0e-6, maxiter=5000
        )[0]

        # 最小奇异值
        s_min = svds(
            operator, k=1, which="SM",
            return_singular_vectors=False,
            tol=1.0e-6, maxiter=5000
        )[0]

        condition_number = (
            float(s_max / s_min)
            if s_min > 0 else float("inf")
        )

        elapsed = time.perf_counter() - start

        return {
            "condition_number": condition_number,
            "condition_sigma_max": float(s_max),
            "condition_sigma_min": float(s_min),
            "condition_time_seconds": float(elapsed),
            "condition_status": "success"
        }

    except Exception as e:
        elapsed = time.perf_counter() - start

        print("\n条件数估计失败：", repr(e))

        return {
            "condition_number": float("nan"),
            "condition_sigma_max": float("nan"),
            "condition_sigma_min": float("nan"),
            "condition_time_seconds": float(elapsed),
            "condition_status": "failed"
        }

    finally:
        x.destroy()
        y.destroy()
        z.destroy()
        w.destroy()
