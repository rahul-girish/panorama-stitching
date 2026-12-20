
import numpy as np
from .pinv_manual import pinv_manual


def test_reference():

    matrices = [
        # Tall matrix
        np.array([
            [1, 2],
            [3, 4],
            [5, 6]
        ], dtype=float),

        # Wide matrix
        np.array([
            [1, 2, 3],
            [4, 5, 6]
        ], dtype=float),

        # Square matrix
        np.array([
            [2, 1],
            [1, 3]
        ], dtype=float),

        # Rank-deficient matrix
        np.array([
            [1, 2],
            [2, 4],
            [3, 6]
        ], dtype=float)
    ]

    for i, A in enumerate(matrices):

        manual = pinv_manual(A)
        reference = np.linalg.pinv(A)

        difference = np.linalg.norm(manual - reference)

        print("\nTest", i + 1)
        print("Manual pseudo-inverse:")
        print(manual)

        print("NumPy pseudo-inverse:")
        print(reference)

        print("Difference:", difference)

        assert np.allclose(manual, reference, atol=1e-5, rtol=1e-5)

    print("\nAll reference comparison tests passed!")


if __name__ == "__main__":
    test_reference()
