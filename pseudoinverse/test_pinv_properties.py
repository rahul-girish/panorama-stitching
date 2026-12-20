
import numpy as np
from .pinv_manual import pinv_manual


def test_properties():

    matrices = [
        np.array([[1, 2], [3, 4], [5, 6]], dtype=float),

        np.array([[1, 2, 3], [4, 5, 6]], dtype=float),

        np.array([[1, 2], [2, 4], [3, 6]], dtype=float),

        np.array([[2, 1], [1, 3]], dtype=float)
    ]

    for i, A in enumerate(matrices):

        A_pinv = pinv_manual(A)

        condition1 = np.linalg.norm(A @ A_pinv @ A - A)

        condition2 = np.linalg.norm(
            A_pinv @ A @ A_pinv - A_pinv
        )

        condition3 = np.linalg.norm(
            (A @ A_pinv).T - (A @ A_pinv)
        )

        condition4 = np.linalg.norm(
            (A_pinv @ A).T - (A_pinv @ A)
        )

        print("\nTest", i + 1)
        print("Condition 1:", condition1)
        print("Condition 2:", condition2)
        print("Condition 3:", condition3)
        print("Condition 4:", condition4)

        assert condition1 < 1e-5
        assert condition2 < 1e-5
        assert condition3 < 1e-5
        assert condition4 < 1e-5

    print("\nAll Moore-Penrose conditions passed!")


if __name__ == "__main__":
    test_properties()
