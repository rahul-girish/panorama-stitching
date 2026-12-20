import numpy as np

try:
    from .homog import build_A   # when used as part of the svd package (e.g. by pseudoinverse/)
except ImportError:
    from homog import build_A    # when run from inside svd/ (uv run main.py)


def svd_manual(A):
    # SVD = U * SIGMA * VT 
    #The working is that we have a matrix A make two symmetric matrices AAT AND ATA
    # eg for a 2*3 a 2*2 S left and a 3*3 S right is made

    # make the square, symmetric matrix A^T A This is what forms the V matrix (9x9 for ours)
    AtA = A.T @ A

    #  eigenvalues and eigenvectors of A^T A
    # eig stands for eigen values it gives eigenvalues smallest first
    eig_vals, eig_vecs = np.linalg.eigh(AtA) #the eigh function gives the vectors and values

    #  sort in descending 
    eig_vals = eig_vals[::-1]
    V = eig_vecs[:, ::-1]  # columns of V are the eigenvectors

    #  singular values = square root of the eigenvalues
    # (clip tiny negatives from rounding, e.g. -1e-15, to 0 so sqrt works)
    s = np.sqrt(np.clip(eig_vals, 0, None))

    # # U = eigenvectors of A A^T 
    # # U and V have the same eigen values if either have extra those are straight up 0 
    # # the sqrt of those values forms the sigma matrix 
    # AAt = A @ A.T
    # eig_vals_u, eig_vecs_u = np.linalg.eigh(AAt)
    # eig_vecs_u = eig_vecs_u[:, ::-1]  # again sort descending

    # # keep only as many columns as singular values rem isnt req
    # U = np.zeros((A.shape[0], len(s)))
    # k = min(A.shape[0], len(s))
    # U[:, :k] = eig_vecs_u[:, :k]

    # # keep eigen vector as positive (if negative both shld follow it) cuz we sorting in descending order 
    # for i in range(k):
    #     if (A @ V[:, i]) @ U[:, i] < 0:
    #         U[:, i] = -U[:, i]

    # A v = sigma u, so u = A v / sigma

    #!!!! DID TEXTBOOK METHOD FIRST A@AT IS MAD HEAVY SINCE V IS ORTHOGONAL VT= V-1 HENCE I JUST DID AV= SIGMA U AND GOT U LIKE THAT (python moment ngl)
    U = np.zeros((A.shape[0], len(s)))
    for i in range(len(s)):
        if s[i] > 1e-7 * s[0]:           # skip sigma = 0, can't divide by it
            U[:, i] = A @ V[:, i] / s[i]

    return U, s, V.T


def solve_manual(coord1, coord2):
    A = build_A(coord1, coord2)  # 2 rows per point pair, Ah = 0
    U, s, Vt = svd_manual(A)     # our SVD
    h = Vt[-1]                   # again last row of Vt is h (established before itself)
    #remember that during explanation we precivsely go tto know sorting has its advantages the vector in VT corresponding 
    # to the largest singular value is projected onto x then second to y and so on 
    # so the one with the smallest is essentially what we want cuz werre tryna get Ah=0 and minimise that
    H = h.reshape(3, 3)          # turn the 9 numbers into the 3x3 matrix
    # scale so h33 = 1 (the degree of freedom thingi) 
    return H / H[2, 2]           
