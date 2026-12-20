
import numpy as np

from .matching import get_matches
from .homog import estimate_homography, apply_h


def test_matching():

    pts1, pts2 = get_matches(
        "images/img1.jpg",
        "images/img2.jpg"
    )

    print("Number of matches:", len(pts1))

    H = estimate_homography(pts1, pts2)

    print("\nEstimated homography:")
    print(H)

    predicted = apply_h(H, pts1)

    errors = np.linalg.norm(predicted - pts2, axis=1)

    print("\nMean reprojection error:", np.mean(errors))
    print("Median reprojection error:", np.median(errors))

    assert np.all(np.isfinite(H))
    assert np.all(np.isfinite(errors))

    print("\nFeature matching and homography test passed!")


if __name__ == "__main__":
    test_matching()
