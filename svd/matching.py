"""Find matching points between two photos with SIFT (for testing only).

OpenCV is used ONLY to find and match features. The homography itself is
estimated by our own code (SVD / eigenvector / pseudo-inverse + RANSAC).

Run:  uv run matching.py images/img1.jpg images/img2.jpg
"""
import sys

import cv2
import numpy as np


def get_matches(path1, path2, ratio=0.75):
    """Return pts1, pts2: float arrays of shape (n, 2). Row i of pts1 matches row i of pts2."""
    # Step 1: load both photos in grayscale (SIFT works on gray images)
    img1 = cv2.imread(path1, cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(path2, cv2.IMREAD_GRAYSCALE)
    if img1 is None:
        raise FileNotFoundError(f"Could not load photo: {path1}")
    if img2 is None:
        raise FileNotFoundError(f"Could not load photo: {path2}")

    # Step 2: find SIFT keypoints and their descriptors in each photo
    sift = cv2.SIFT.create()
    kp1, des1 = sift.detectAndCompute(img1, None)
    kp2, des2 = sift.detectAndCompute(img2, None)
    if des1 is None or des2 is None or len(kp1) < 2 or len(kp2) < 2:
        raise ValueError("Not enough keypoints found in one of the photos.")

    # Step 3: for each descriptor in photo 1, find its 2 closest descriptors in photo 2
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    knn = matcher.knnMatch(des1, des2, k=2)

    # Step 4: ratio test, keep a match only if the best is clearly better than the 2nd best
    good = [pair[0] for pair in knn
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance]

    # Step 5: a homography needs at least 4 point pairs
    if len(good) < 4:
        raise ValueError(f"Only {len(good)} matches found, need at least 4.")

    # Step 6: turn the matches into (x, y) arrays, same order in both
    pts1 = np.array([kp1[m.queryIdx].pt for m in good], dtype=float)
    pts2 = np.array([kp2[m.trainIdx].pt for m in good], dtype=float)
    return pts1, pts2


if __name__ == "__main__":
    # Step 1: read the two photo paths from the command line
    if len(sys.argv) != 3:
        print("Usage: uv run matching.py <photo1> <photo2>")
        sys.exit(1)
    path1, path2 = sys.argv[1], sys.argv[2]

    # Step 2: find the matches
    pts1, pts2 = get_matches(path1, path2)
    print(f"Number of matches: {len(pts1)}")

    # Step 3: save the points so our homography code can load them
    np.savez("matches.npz", pts1=pts1, pts2=pts2)
    print("Saved points to matches.npz")

    # Step 4: save a picture of the matches: photos side by side, a line per match
    img1 = cv2.imread(path1)
    img2 = cv2.imread(path2)
    if img1 is None or img2 is None:  # imread gives None if a photo can't be read
        raise FileNotFoundError("Could not load the photos to draw the matches.")
    h = max(img1.shape[0], img2.shape[0])
    picture = np.zeros((h, img1.shape[1] + img2.shape[1], 3), dtype=np.uint8)
    picture[:img1.shape[0], :img1.shape[1]] = img1
    picture[:img2.shape[0], img1.shape[1]:] = img2
    for (x1, y1), (x2, y2) in zip(pts1, pts2):
        start = (int(x1), int(y1))
        end = (int(x2) + img1.shape[1], int(y2))  # shift x: photo 2 is on the right
        cv2.line(picture, start, end, (0, 255, 0), 1)
    cv2.imwrite("matches.jpg", picture)
    print("Saved picture to matches.jpg")
