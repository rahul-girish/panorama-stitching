
import numpy as np
from svd.svd_manual import svd_manual
def pinv_manual(A):

    A = np.array(A, dtype=float)

    if A.ndim != 2:
        raise ValueError("Input must be a 2D matrix")

    if not np.all(np.isfinite(A)):
        raise ValueError("Matrix contains invalid values")

    m, n = A.shape

    # Step 1: Perform SVD
    U, s, Vt = svd_manual(A)

    # Step 2: Calculate numerical tolerance
    if len(s) == 0 or s[0] == 0:
        return np.zeros((n, m))

    tolerance = max(m, n) * np.finfo(float).eps * s[0]

    # Step 3: Calculate reciprocal of singular values
    s_inv = np.zeros(len(s))

    for i in range(len(s)):
        if s[i] > tolerance:
            s_inv[i] = 1.0 / s[i]

    # Step 4: Construct Sigma+
    Sigma_inv = np.diag(s_inv)

    # Step 5: Calculate pseudo-inverse
    A_pinv = Vt.T @ Sigma_inv @ U.T

    return A_pinv
