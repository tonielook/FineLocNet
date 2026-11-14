"""ROI detection for saturated GPP DNA images."""

from typing import List, Tuple

import numpy as np
from scipy.ndimage import find_objects, gaussian_filter, label, maximum_filter
from scipy.spatial import cKDTree

from ._roi_geometry import (
    BEAD_MARGIN,
    CUTOFF_REL,
    FILTER_SIGMA,
    MIN_DISTANCE,
    ROI_SIZE,
    Roi,
    compute_mip,
    plan_rois,
)


MAX_DETECTED_PEAKS = 512


def detect_beads_smap(
    mip_image: np.ndarray,
    filter_sigma: float = FILTER_SIGMA,
    cutoff_rel: float = CUTOFF_REL,
    min_distance: int = MIN_DISTANCE,
    roi_margin: int = 10,
) -> List[Tuple[float, float, float]]:
    """Detect one representative per connected local-maximum plateau.

    The CFP images contain large saturated regions. The original implementation
    returned every pixel in those plateaus and then ran an O(N^2) deduplication
    loop. This version labels connected plateau pixels, reduces each component
    to one representative, and applies distance suppression with a KD-tree.
    """
    image = np.asarray(mip_image, dtype=np.float64)
    image = image - float(image.min())
    kernel_radius = int(round(filter_sigma * 3 / 2))
    filtered = gaussian_filter(
        image,
        sigma=filter_sigma,
        truncate=kernel_radius / filter_sigma,
    )

    height, width = filtered.shape
    central = filtered[
        roi_margin : height - roi_margin,
        roi_margin : width - roi_margin,
    ].ravel()
    if central.size == 0:
        central = filtered.ravel()
    lower_quantile = float(np.quantile(central, 0.30))
    background = central[central <= lower_quantile]
    background_mean = float(background.mean() if background.size else central.mean())
    background_std = float(background.std() if background.size else central.std())
    flat = filtered.ravel()
    top_count = min(5, flat.size)
    top_mean = float(np.partition(flat, flat.size - top_count)[-top_count:].mean())
    cutoff = background_mean + max(
        2.5 * background_std,
        (top_mean - background_mean) / 15.0,
    )
    cutoff *= float(cutoff_rel)

    peak_mask = (filtered == maximum_filter(filtered, size=3, mode="nearest")) & (
        filtered > cutoff
    )
    if roi_margin > 0:
        peak_mask[:roi_margin, :] = False
        peak_mask[-roi_margin:, :] = False
        peak_mask[:, :roi_margin] = False
        peak_mask[:, -roi_margin:] = False

    if not peak_mask.any():
        y, x = np.unravel_index(np.argmax(filtered), filtered.shape)
        return [(float(x), float(y), float(filtered[y, x]))]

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
    frame_shape = stack.shape[1:] if stack.ndim == 3 else stack.shape
    rois = plan_rois(
        beads,
        frame_shape,
        roi_size=roi_size,
        bead_margin=bead_margin,
    )
    return rois, beads, mip
