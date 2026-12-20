
import numpy as np
from .homog import estimate_homography, apply_h


def generate_points(H, coord1):
    coord2 = []

    for point in coord1:
        p = np.array([point[0], point[1], 1.0])
        transformed = H @ p

        u = transformed[0] / transformed[2]
        v = transformed[1] / transformed[2]

        coord2.append([u, v])

    return np.array(coord2)


def test_homography():

    coord1 = np.array([
        [100, 100],
        [200, 100],
        [200, 200],
        [100, 200],
        [150, 150],
        [250, 150],
        [300, 250],
        [80, 300],
        [400, 100],
        [350, 350]
    ], dtype=float)

    homographies = [
        np.array([
            [1.2, 0.2, 50],
            [0.1, 1.1, 30],
            [0.001, 0.002, 1]
        ]),

        np.array([
            [0.9, -0.3, 100],
            [0.3, 0.9, 60],
            [0.0005, -0.001, 1]
        ]),

        np.array([
            [1.5, 0.1, -40],
            [-0.2, 1.3, 80],
            [0.002, 0.001, 1]
        ])
    ]

    for i, H_true in enumerate(homographies):

        coord2 = generate_points(H_true, coord1)

        H_estimated = estimate_homography(coord1, coord2)

        predicted = apply_h(H_estimated, coord1)

        error = np.mean(
            np.linalg.norm(predicted - coord2, axis=1)
        )

        matrix_difference = np.linalg.norm(
            H_true - H_estimated
        )

        print(f"\nTest {i + 1}")
        print("Actual H:")
        print(H_true)

        print("Estimated H:")
        print(H_estimated)

        print("Matrix difference:", matrix_difference)
        print("Mean reprojection error:", error)

        assert np.allclose(
            H_true, H_estimated, rtol=1e-3, atol=1e-2
        )

        assert error < 1e-2

    print("\nAll homography tests passed!")


if __name__ == "__main__":
    test_homography()
