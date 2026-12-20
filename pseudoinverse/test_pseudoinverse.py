import numpy as np

from .pinv_manual import pinv_manual
from .pinv_solve import pinv_solve



def test_pinv():

    A = np.array([
        [1, 0],
        [0, 1],
        [1, 1]
    ], dtype=float)

    b = np.array([2, 3, 5], dtype=float)

    A_pinv = pinv_manual(A)
    x = pinv_solve(A, b)

    print("Pseudo-inverse:")
    print(A_pinv)

    print("\nSolution:")
    print(x)

    residual = A.T @ (A @ x - b)

    print("\nNormal equations residual:")
    print(np.linalg.norm(residual))

    assert np.linalg.norm(residual) < 1e-11

    print("\nTest passed!")


if __name__ == "__main__":
    test_pinv()
