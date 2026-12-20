
import numpy as np
from .homog import estimate_homography, apply_h


def test_noisy_homography():

    np.random.seed(42)

    # Generate 100 random source points
    coord1 = np.random.uniform(50, 500, (100, 2))

    # Define the actual homography
    H_true = np.array([
        [1.2, 0.2, 50],
        [0.1, 1.1, 30],
        [0.0005, 0.0008, 1]
    ], dtype=float)

    # Generate perfect destination coordinates
    coord2_clean = apply_h(H_true, coord1)

    # Test different noise levels
    noise_levels = [0.5, 1.0, 2.0]

    for noise in noise_levels:

        # Add random noise to destination coordinates
        noise_values = np.random.normal(
            0, noise, coord2_clean.shape
        )

        coord2_noisy = coord2_clean + noise_values

        # Estimate homography using noisy coordinates
        H_estimated = estimate_homography(coord1, coord2_noisy)

        # Calculate predicted coordinates
        predicted = apply_h(H_estimated, coord1)

        # Compare predictions against perfect coordinates
        errors = np.linalg.norm(
            predicted - coord2_clean, axis=1
        )

        rmse = np.sqrt(np.mean(errors ** 2))

        print("\nNoise level:", noise)
        print("Estimated homography:")
        print(H_estimated)
        print("RMSE against clean coordinates:", rmse)

        assert np.all(np.isfinite(H_estimated))
        assert np.all(np.isfinite(errors))

    print("\nAll noisy homography tests completed!")


if __name__ == "__main__":
    test_noisy_homography()
