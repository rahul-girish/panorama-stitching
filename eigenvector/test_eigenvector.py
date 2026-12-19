
import numpy as np

from homography_ev import compute_homography, apply_h


# Define original points
pts1 = np.array([
    [0, 0],
    [1, 0],
    [1, 1],
    [0, 1],
    [2, 1],
    [3, 2]
], dtype=np.float64)


#Define a known homography matrix
H_original = np.array([
    [2, 0, 3],
    [0, 2, 4],
    [0, 0, 1]
], dtype=np.float64)


#Generate corresponding points using the known homography
pts2 = apply_h(H_original, pts1)


#Estimate the homography using our implementation
H_estimated, min_index, h = compute_homography(pts1, pts2)


#Apply the estimated homography to the original points
pts2_estimated = apply_h(H_estimated, pts1)


#Display results
print("Original Homography:")
print(H_original)

print("\nEstimated Homography:")
print(H_estimated)

print("\nIndex of smallest eigenvalue:")
print(min_index)

print("\nEstimated Eigenvector:")
print(h)

print("\nExpected transformed points:")
print(pts2)

print("\nEstimated transformed points:")
print(pts2_estimated)


#Check whether the implementation works
if np.allclose(pts2, pts2_estimated, atol=1e-6):
    print("\nTEST PASSED: Homography estimation is working!")
else:
    print("\nTEST FAILED: Homography estimation needs debugging.")
