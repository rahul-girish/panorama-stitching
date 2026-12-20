import time
import numpy as np
import matplotlib.pyplot as plt
from homog import apply_h, build_A
from svd_manual import svd_manual

H_ans = np.array([[2, 0, 1],
                  [0, 2, 1],
                  [1, 0, 1]], dtype=float)
rng = np.random.default_rng(0)                  # same random points every run
sizes = [50, 100, 500, 1000, 5000, 10000, 50000]   # number of (x,y) pairs that match in both images just to plot graph so many i did off 


def numpy_svd(A):
    return np.linalg.svd(A, full_matrices=False)
    #the inbuilt function 


def time_it(func, A, repeats=30):
    func(A)                                     # warm-up, not counted
    times = [] #i used ai for ts too slop the syntax is
    for i in range(repeats):
        start = time.perf_counter()
        func(A)
        times.append(time.perf_counter() - start)
    return np.median(times)                     # middle value, in seconds


manual_times = [] #array for two times 
numpy_times = []
for n in sizes:
    coord1 = rng.uniform(0, 1, size=(n, 2))
    coord2 = apply_h(H_ans, coord1)
    A = build_A(coord1, coord2)                 # form A
    manual_times.append(time_it(svd_manual, A))
    numpy_times.append(time_it(numpy_svd, A))
    print(n, round(manual_times[-1] * 1000, 3), "ms",
          round(numpy_times[-1] * 1000, 3), "ms")

# slope of the line on log axes, using the 4 biggest sizes 
x = np.log(sizes[-4:])
slope_manual = np.polyfit(x, np.log(manual_times[-4:]), 1)[0]
slope_numpy = np.polyfit(x, np.log(numpy_times[-4:]), 1)[0]
print("slopes:", round(slope_manual, 2), round(slope_numpy, 2))

plt.loglog(sizes, manual_times, "o-", label=f"our SVD (slope {slope_manual:.2f})")
plt.loglog(sizes, numpy_times, "s-", label=f"NumPy SVD (slope {slope_numpy:.2f})")
plt.xlabel("number of matches n")
plt.ylabel("time (seconds)")
plt.title("SVD time vs number of matches")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.savefig("timing_svd.png", dpi=200)
