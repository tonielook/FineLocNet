"""ROI detection for saturated GPP DNA images."""

from typing import List, Tuple

import numpy as np
from scipy.ndimage import (
    find_objects,
    gaussian_filter,
    label,
    map_coordinates,
    maximum_filter,
)
from scipy.spatial import cKDTree

from ._roi_geometry import (
    BEAD_MARGIN,
    FILTER_SIGMA,
    MIN_DISTANCE,
    ROI_SIZE,
    Roi,
    compute_mip,
    plan_rois,
)


MAX_DETECTED_PEAKS = 512
CUTOFF_REL = 10
ROI_DETECTION_METHOD = "local_contrast_mip"


def _local_background(filtered: np.ndarray, y: np.ndarray, x: np.ndarray):
    """Interpolate the median and robust noise from roughly ROI-sized tiles."""
    height, width = filtered.shape
    y_edges, x_edges = (
        np.linspace(0, length, max(1, round(length / ROI_SIZE)) + 1, dtype=int)
        for length in (height, width)
    )
    shape = (len(y_edges) - 1, len(x_edges) - 1)
    medians = np.empty(shape)
    noise = np.empty(shape)
    for row, (top, bottom) in enumerate(zip(y_edges[:-1], y_edges[1:])):
        for col, (left, right) in enumerate(zip(x_edges[:-1], x_edges[1:])):
            tile = filtered[top:bottom, left:right]
            median = np.median(tile)
            medians[row, col] = median
            noise[row, col] = 1.4826 * np.median(np.abs(tile - median))
    coordinates = [
        np.interp(pixels, (edges[:-1] + edges[1:] - 1) / 2, np.arange(len(edges) - 1))
        for pixels, edges in ((y, y_edges), (x, x_edges))
    ]
    return (
        map_coordinates(medians, coordinates, order=1, mode="nearest"),
        map_coordinates(noise, coordinates, order=1, mode="nearest"),
    )


def detect_beads_smap(
    mip_image: np.ndarray,
    filter_sigma: float = FILTER_SIGMA,
    cutoff_rel: float = CUTOFF_REL,
    min_distance: int = MIN_DISTANCE,
    roi_margin: int = 10,
) -> List[Tuple[float, float, float]]:
    """Find positive, locally prominent peaks in the temporal maximum projection."""
    image = np.asarray(mip_image, dtype=np.float64)
    if image.ndim != 2 or not image.size or not np.isfinite(image).all():
        raise ValueError("ROI detection requires a finite 2D intensity projection.")
    if not np.isfinite(cutoff_rel) or cutoff_rel <= 0:
        raise ValueError("The ROI detection cutoff must be positive and finite.")
    if not np.isfinite(filter_sigma) or filter_sigma <= 0:
        raise ValueError("The ROI detection filter scale must be positive and finite.")
    image = image - image.min()
    kernel_radius = int(round(filter_sigma * 3 / 2))
    filtered = gaussian_filter(
        image, sigma=filter_sigma, radius=kernel_radius
    ) - gaussian_filter(image, sigma=3 * filter_sigma)

    height, width = filtered.shape
    noise_floor = 64 * np.finfo(image.dtype).eps * max(1.0, float(image.max()))
    peak_mask = (filtered == maximum_filter(filtered, size=3, mode="nearest")) & (
        filtered > noise_floor
    )
    if roi_margin > 0:
        peak_mask[:roi_margin, :] = False
        peak_mask[-roi_margin:, :] = False
        peak_mask[:, :roi_margin] = False
        peak_mask[:, -roi_margin:] = False

    y, x = np.nonzero(peak_mask)
    if not x.size:
        return []
    background, noise = _local_background(filtered, y, x)
    # A spot must rise above its surroundings in both directions. This
    # rejects ridges and illumination edges that can look like local maxima.
    offset = max(1, round(2.5 * filter_sigma))
    horizontal = np.minimum(
        filtered[y, np.maximum(0, x - offset)],
        filtered[y, np.minimum(width - 1, x + offset)],
    )
    vertical = np.minimum(
        filtered[np.maximum(0, y - offset), x],
        filtered[np.minimum(height - 1, y + offset), x],
    )
    prominence = filtered[y, x] - np.maximum.reduce(
        [np.zeros_like(background), background, horizontal, vertical]
    )
    keep = prominence > cutoff_rel * np.maximum(noise, noise_floor)
    peak_mask[y[~keep], x[~keep]] = False
    if not keep.any():
        return []

    components, _ = label(peak_mask, structure=np.ones((3, 3), dtype=np.uint8))
    candidates = []
    for component_id, component_slice in enumerate(find_objects(components), start=1):
        if component_slice is None:
            continue
        local_y, local_x = np.nonzero(components[component_slice] == component_id)
        center_y = float(local_y.mean())
        center_x = float(local_x.mean())
        nearest = np.argmin((local_y - center_y) ** 2 + (local_x - center_x) ** 2)
        y = int(local_y[nearest] + component_slice[0].start)
        x = int(local_x[nearest] + component_slice[1].start)
        candidates.append((float(x), float(y), float(filtered[y, x])))

    candidates.sort(key=lambda item: item[2], reverse=True)
    if len(candidates) > MAX_DETECTED_PEAKS:
        candidates = candidates[:MAX_DETECTED_PEAKS]
    if len(candidates) < 2 or min_distance <= 0:
        return candidates

    coordinates = np.asarray(
        [[candidate[0], candidate[1]] for candidate in candidates],
        dtype=np.float64,
    )
    tree = cKDTree(coordinates)
    suppressed = np.zeros(len(candidates), dtype=bool)
    kept = []
    for index, candidate in enumerate(candidates):
        if suppressed[index]:
            continue
        kept.append(candidate)
        neighbors = tree.query_ball_point(
            coordinates[index], r=max(0.0, float(min_distance) - 1e-9)
        )
        suppressed[neighbors] = True
    return kept


def plan_rois_for_stack(
    stack: np.ndarray,
    roi_size: int = ROI_SIZE,
    bead_margin: int = BEAD_MARGIN,
    cutoff_rel: float = CUTOFF_REL,
    filter_sigma: float = FILTER_SIGMA,
    min_distance: int = MIN_DISTANCE,
) -> Tuple[List[Roi], List[Tuple[float, float, float]], np.ndarray]:
    mip = compute_mip(stack)
    beads = detect_beads_smap(
        mip,
        filter_sigma=filter_sigma,
        cutoff_rel=cutoff_rel,
        min_distance=min_distance,
    )
    if not beads:
        return [], [], mip
    frame_shape = stack.shape[1:] if stack.ndim == 3 else stack.shape
    rois = plan_rois(
        beads,
        frame_shape,
        roi_size=roi_size,
        bead_margin=bead_margin,
    )
    return rois, beads, mip
