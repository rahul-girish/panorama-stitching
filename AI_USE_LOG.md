# AI Use Log

**Member:** Suhayb
**Tool:** Claude Code (Claude Opus 5.5), used in the terminal

---

### 2026-12-19: Feature matching script for testing
essentially a make opencv just for testing
**Asked:** Write `svd/matching.py`: SIFT keypoints, BFMatcher `knnMatch` with the ratio test, return the matching points as two (n, 2) arrays, and save `matches.npz` and a picture of the matches. OpenCV only for matching, no `findHomography` or RANSAC.
**AI response:** Wrote the script and tested it on a synthetic image and a shifted copy (all 4459 matches had the correct shift).
**Kept:** The script, used for testing only. It isn't part of the homography method.

### 2026-12-19: Checking my SVD solver
**Asked:** how do i make the solver more robuts
**AI response:** Pointed out that I had already written `solve` in `svd_solve.py`, and tested it against a known H (correct to about 1e-14). It suggested adding normalisation and a check for fewer than 4 points.
**Kept:** My own solver, unchanged.

### 2026-12-19: Why not U = A V Σ⁻¹ instead?
**Asked:** why do u suggest using inverse instead 
**AI response:** Put my code in and commented out the AAᵀ version. It confirmed this gives matching signs automatically and still rebuilds A (error about 1e-15).
**Kept:** My Av/σ version is the one used now.

### 2026-12-19: Why is h = Vt[-1]?
**Asked:** Why is h the last row of Vᵀ?
**AI response:** We want the smallest ‖Ah‖ with ‖h‖ = 1. Writing h in terms of the columns of V gives ‖Ah‖² = Σ cᵢ²σᵢ², which is smallest when all the weight is on the smallest σ. That is the last column of V, which is the last row of Vᵀ.
**Kept:** Explanation only, used in my comments and the report.

### 2026-12-20: Editor errors in matching.py
**Asked:** Fix the red errors from the editor (Pyright) in `matching.py`: `SIFT_create is not a known attribute`, and `shape is not a known attribute of None`.
**AI response:** The code ran fine. These were type-checker errors. It used `cv2.SIFT.create()`, which the OpenCV type hints list, and added a None check after `cv2.imread`.
**Kept:** Both fixes.

### 2026-12-20: Git questions
**Asked:** How to pull my teammate's changes, and which files to commit.
**AI response:** Explained `git pull --ff-only` and listed the files that had changed.
**Kept:** Used the commands.

### 2026-12-20: Relative imports
**Asked:** My teammate changed my import to a relative one (`from .homog import build_A`) and added `__init__.py`. Is that OK?
**AI response:** Relative imports only work when the file is run as part of a package (`python -m svd.main` from the repo root), so `uv run main.py` broke. It fixed this with a `try`/`except ImportError` that tries the relative import first and falls back to the plain one, so both ways work.
**Kept:** The fix.
