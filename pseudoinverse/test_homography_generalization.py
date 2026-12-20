
import numpy as np
from .homog import estimate_homography, apply_h


def test_generalization():

    np.random.seed(42)

    coord1 = np.random.uniform(50, 500, (100, 2))

    H_true = np.array([
        [1.2, 0.2, 50],
        [0.1, 1.1, 30],
        [0.0005, 0.0008, 1]
    ], dtype=float)

    coord2_clean = apply_h(H_true, coord1)

    # First 80 points for training
    train1 = coord1[:80]
    train2_clean = coord2_clean[:80]

    # Remaining 20 points for testing
    test1 = coord1[80:]
    test2_clean = coord2_clean[80:]

    noise_levels = [0.5, 1.0, 2.0]

    for noise in noise_levels:

        noise_values = np.random.normal(
            0, noise, train2_clean.shape
        )

        train2_noisy = train2_clean + noise_values

        H_estimated = estimate_homography(
            train1, train2_noisy
        )

        # Evaluate only on unseen points
        predicted = apply_h(H_estimated, test1)

        errors = np.linalg.norm(
            predicted - test2_clean, axis=1
        )

        rmse = np.sqrt(np.mean(errors ** 2))
        mean_error = np.mean(errors)

        print("\nNoise level:", noise)
        print("Test RMSE:", rmse)
        print("Mean test error:", mean_error)

        assert np.all(np.isfinite(H_estimated))
        assert np.all(np.isfinite(errors))

    print("\nAll generalization tests completed!")


if __name__ == "__main__":
    test_generalization()
