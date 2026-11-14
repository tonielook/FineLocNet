"""Bounded, read-only TIFF access and the established review transforms."""

import re
from collections import OrderedDict

import numpy as np
import tifffile

FRAME_OFFSETS = (-20, -10, -5, -1, 0, 1, 5, 10, 20)
DECISION_COLORS = {"accept": "#16805f", "reject": "#c94343", "needs_review": "#b87813"}


def natural_key(value):
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", str(value))]


def finite(value):
    try:
        return bool(np.isfinite(float(value)))
    except (ValueError, TypeError):
        return False


def true_value(value):
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes")
    return bool(value) if finite(value) else False


class TiffPageCache:
    """Limit open handles and cached pages; never modify a source TIFF."""

    def __init__(self, max_pages=48, max_files=8):
        self.max_pages = max_pages
        self.max_files = max_files
        self._files = OrderedDict()
        self._pages = OrderedDict()

    def _get_file(self, path):
        path = str(path)
        if path not in self._files:
            self._files[path] = tifffile.TiffFile(path)
            while len(self._files) > self.max_files:
                _, handle = self._files.popitem(last=False)
                handle.close()
        self._files.move_to_end(path)
        return self._files[path]

    def frame_count(self, path):
        return len(self._get_file(path).pages)

    def frame(self, path, index):
        key = (str(path), int(index))
        if key not in self._pages:
            image = self._get_file(path).pages[int(index)].asarray()
            if image.ndim != 2:
                raise ValueError("Review requires grayscale TIFF pages, not RGB or channels.")
            self._pages[key] = image
            while len(self._pages) > self.max_pages:
                self._pages.popitem(last=False)
        self._pages.move_to_end(key)
        return self._pages[key]

    def close(self):
        self._pages.clear()
        for handle in self._files.values():
            handle.close()
        self._files.clear()


def normalized_crop(frame, row, crop_half=44):
    """Use one per-bead full-z transform, not independent frame contrast."""
    frame = np.asarray(frame)
    x, y = float(row["x"]), float(row["y"])
    xi, yi = int(round(x)), int(round(y))
    r0, r1 = max(0, yi - crop_half), min(frame.shape[0], yi + crop_half)
    c0, c1 = max(0, xi - crop_half), min(frame.shape[1], xi + crop_half)
    crop = frame[r0:r1, c0:c1].astype(np.float64)
    if not crop.size:
        raise ValueError("Candidate coordinates lie outside the source frame.")
    median = row.get("review_norm_median", np.nan)
    scale = row.get("review_norm_scale", np.nan)
    low = row.get("review_norm_display_low_z", -2.0)
    high = row.get("review_norm_display_high_z", 8.0)
    median = float(median) if finite(median) else float(np.median(crop))
    scale = float(scale) if finite(scale) and float(scale) > 0 else max(float(crop.std()), 1.0)
    if not finite(low) or not finite(high) or float(high) <= float(low):
        low, high = np.percentile((crop - median) / scale, [1.0, 99.5])
    normalized = np.clip(((crop - median) / scale - float(low)) /
                         max(float(high) - float(low), 1e-9), 0, 1)
    return normalized, x - c0, y - r0


def center_thumbnail_crop(crop, bead_x, bead_y, fraction=1 / 3):
    height, width = crop.shape[:2]
    size = max(1, int(round(min(height, width) * fraction)))
    x = int(np.clip(round(bead_x - size / 2), 0, width - size))
    y = int(np.clip(round(bead_y - size / 2), 0, height - size))
    return crop[y:y + size, x:x + size]
