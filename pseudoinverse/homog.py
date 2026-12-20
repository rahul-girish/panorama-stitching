
import numpy as np
from .pinv_manual import pinv_manual


def build_A(coord1, coord2):
    coord1 = np.array(coord1, dtype=float)
    coord2 = np.array(coord2, dtype=float)

    if coord1.shape != coord2.shape:
        raise ValueError("Both coordinate arrays must have the same shape")

    if coord1.ndim != 2 or coord1.shape[1] != 2:
        raise ValueError("Coordinates must have shape (N, 2)")

    if len(coord1) < 4:
        raise ValueError("At least 4 point correspondences are required")

    A = []

    for i in range(len(coord1)):
        x, y = coord1[i]
        u, v = coord2[i]

        row1 = [x, y, 1, 0, 0, 0, -u*x, -u*y, -u]
        row2 = [0, 0, 0, x, y, 1, -v*x, -v*y, -v]

        A.append(row1)
        A.append(row2)

    return np.array(A, dtype=float)


def estimate_homography(coord1, coord2):
    A = build_A(coord1, coord2)

    # Separate the first 8 columns and the last column
    M = A[:, 0:8]
    b = -A[:, 8]

    # Solve Mq = b using the manual pseudo-inverse
    M_pinv = pinv_manual(M)
    q = M_pinv @ b

    # Construct the 3x3 homography matrix
    h = np.append(q, 1.0)
    H = h.reshape(3, 3)

    return H


def apply_h(H, pts):
    pts = np.array(pts, dtype=float)

    one = np.ones((len(pts), 1))
    coords = np.hstack([pts, one])

    transformed = coords @ H.T

    return transformed[:, :2] / transformed[:, 2:]

