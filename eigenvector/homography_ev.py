import numpy as np

def build_matrix_A(pts1, pts2):
    """
    Building the DLT matrix A using pts1 and pts2.
    
    pts1 contains points from the 1st image and pts2 contains the corresponding images from pts1 in pts2.
    
    The function returns the matrix A 
    """

    if len(pts1) != len(pts2):
        raise ValueError("The number of points in pts1 and pts2 must be equal.")
    if len(pts1) < 4:
        raise ValueError("A minimum of 4 points required to compute the homography.") #If we have less than 4 points we cannot compute the homography matrix as it will be underdetermined

    rows = []

    for (x, y), (u,v) in zip(pts1, pts2):
        rows.append([x, y, 1, 0, 0, 0, -u*x, -u*y, -u]) 
        rows.append([0, 0, 0, x, y, 1, -v*x, -v*y, -v])
        #obtaining the 2 rows for each point correspondence as per the DLT algorithm. The first row corresponds to the x-coordinate and the second row corresponds to the y-coordinate of the transformed point.

    return np.array(rows, dtype=np.float64)

def compute_homography(pts1, pts2):
    """
    Compute the homography matrix using the DLT algorithm.
    
    pts1 contains points from the 1st image and pts2 contains the corresponding images from pts1 in pts2.
    
    The function returns the homography matrix H.
    """
    A = build_matrix_A(pts1, pts2)

    B = A.T @ A #Obtaining the real symmetrix matrix B

    eigenvalues, eigenvectors = np.linalg.eigh(B) #The eigh function reduces the symmetric matrix to tridiagonal form, then QR-based or related numerical algorithms to compute its eigenvalues and eigenvectors.

    min_eignenvalue = np.argmin(eigenvalues) #Getting the minimum eigen value index

    h = eigenvectors[:, min_eignenvalue] #Getting the corresponding vector

    H = h.reshape(3, 3)

    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2] #Normalizing the homography matrix so that the bottom-right element is 1. Just ensures that the multiples are not taken, avoidds repetition

    return H, min_eignenvalue, h


def apply_h(H, pts):
    """
    Apply the homography matrix H to a collection of 2D points.

    Returns:
        Transformed 2D points.
    """

    one = np.ones((len(pts), 1)) #converting (x,y) to (x,y,1) for matrix multiplication with H

    coords = np.hstack([pts, one]) #adding the coordinate to the points to make them homogeneous coordinates

    transformed = coords @ H.T #Getting the transformed points 

    return transformed[:, :2] / transformed[:, 2:] #GEt them back to 2D coordinates
