
import time
import numpy as np
import matplotlib.pyplot as plt

from homography_ev import build_matrix_A, apply_h


H_ans = np.array([
    [2, 0, 1],
    [0, 2, 1],
    [1, 0, 1]
], dtype=float)

rng = np.random.default_rng(0)

sizes = [50, 100, 500, 1000, 5000, 10000, 50000]


# Our eigenvector-based homography method
def eigen_method(A):
    B = A.T @ A

    eigenvalues, eigenvectors = np.linalg.eigh(B)

    min_index = np.argmin(eigenvalues)

    h = eigenvectors[:, min_index]

    return h


# Measure execution time
def time_it(func, A, repeats=10):
    func(A)  # Warm-up

    times = []

    for _ in range(repeats):
        start = time.perf_counter()
        func(A)
        times.append(time.perf_counter() - start)

    return np.median(times)


eigen_times = []


for n in sizes:

    # Generate corresponding points
    pts1 = rng.uniform(0, 1, size=(n, 2))
    pts2 = apply_h(H_ans, pts1)

    # Construct DLT matrix
    A = build_matrix_A(pts1, pts2)

    # Measure execution time
    elapsed = time_it(eigen_method, A)

    eigen_times.append(elapsed)

    print(n, round(elapsed * 1000, 3), "ms")


# Calculate approximate scaling slope
x = np.log(sizes[-4:])
slope = np.polyfit(x, np.log(eigen_times[-4:]), 1)[0]

print("\nEigenvector method slope:", round(slope, 2))


# Plot execution time
plt.loglog(
    sizes,
    eigen_times,
    "o-",
    label=f"Eigenvector method (slope {slope:.2f})"
)

plt.xlabel("Number of matching points")
plt.ylabel("Execution time (seconds)")
plt.title("Eigenvector Method: Execution Time vs Number of Points")

plt.legend()
plt.grid(True, which="both", alpha=0.3)

plt.savefig("eigenvector/timing.png", dpi=200)
plt.show()
