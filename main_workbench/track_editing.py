"""Robust jump detection used by the manual track-review workflow."""

import numpy as np
from scipy.ndimage import median_filter


def detect_jump_outliers(tracks, k=5.0, window=15, min_len=5, max_iter=6):
    """Return original (DNA ID, frame) pairs; do not modify the input."""
    out = []
    for bead_id, trajectory in tracks.groupby("id"):
        trajectory = trajectory.sort_values("frame")
        n = len(trajectory)
        if n < min_len:
            continue
        frames = trajectory["frame"].to_numpy()
        indices = np.arange(n)
        width = min(int(window), n)
        if width % 2 == 0:
            width -= 1
        if width < 3:
            continue
        flagged = np.zeros(n, dtype=bool)
        for axis in ("x", "y", "z"):
            values = trajectory[axis].to_numpy(dtype=float)
            steps = np.abs(np.diff(values))
            if not steps.size:
                continue
            step_mad = np.median(np.abs(steps - np.median(steps)))
            step_scale = 1.4826 * step_mad
            if step_scale < 1e-9:
                step_scale = float(np.median(steps))
            bad = np.zeros(n, dtype=bool)
            for _ in range(int(max_iter)):
                good = ~bad
                if good.sum() < 2:
                    break
                baseline = np.interp(indices, indices[good], values[good])
                baseline = median_filter(baseline, size=width, mode="nearest")
                residuals = np.abs(values - baseline)
                good_residuals = residuals[good]
                mad = np.median(np.abs(good_residuals - np.median(good_residuals)))
                scale = max(1.4826 * mad, step_scale)
                if scale < 1e-9:
                    break
                new_bad = bad | (residuals > k * scale)
                if np.array_equal(new_bad, bad):
                    break
                bad = new_bad
            flagged |= bad
        out.extend((int(bead_id), int(frames[index])) for index in np.where(flagged)[0])
    return out
