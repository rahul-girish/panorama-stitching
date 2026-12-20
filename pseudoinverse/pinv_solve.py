
import numpy as np
from .pinv_manual import pinv_manual

def pinv_solve(A, b):

    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)

    if A.ndim != 2:
        raise ValueError("A must be a 2D matrix")

    if b.ndim != 1 or b.shape[0] != A.shape[0]:
        raise ValueError("Invalid dimensions of b")

    # Step 1: Calculate pseudo-inverse
    A_pinv = pinv_manual(A)

    # Step 2: Solve x = A+ b
    x = A_pinv @ b

    return x
