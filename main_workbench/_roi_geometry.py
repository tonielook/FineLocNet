"""ROI planning for large frames.

A trained FineLocNet model only handles fixed ``ROI_SIZE`` x ``ROI_SIZE``
crops (176x176 here).  Raw videos can be any size (e.g. 512x512), so before
inference each video is reduced to a set of ROI boxes that:

  1. Together cover every detected bead.
  2. Keep each bead fully inside at least one ROI (no cut-off PSF rings), with a
     generous ``BEAD_MARGIN`` (30 px) "edge guard" so the bead's home ROI sees
     its whole PSF well clear of every border.
  3. Stay within the frame bounds.

The bead detection re-uses the SMAP-style approach from
``L4video_preps_smap_peakfind_v4.py``: maximum-intensity projection (MIP)
across frames -> Gaussian pre-filter -> local-maxima peak finding with a
dynamic cutoff.

Boxes are placed greedily: starting from the bead nearest the (weighted)
centre, each still-uncovered bead seeds a new ROI positioned so the bead sits
as close to the ROI centre as the frame border allows, then every other bead
that fully fits inside that ROI (with ``BEAD_MARGIN`` px clearance) is marked
covered.

Why the 30 px edge guard matters: ROIs overlap in dense fields, so a bead that
is well centred in its home ROI can still fall in the *edge band* of a
neighbouring ROI, where its PSF is clipped and the network emits a partial /
biased detection.  Keeping each bead >= ``BEAD_MARGIN`` px inside its home ROI
guarantees one clean centred detection, and the stitch step
(:meth:`VideoResult.stitch_detections`) drops detections that land inside the
edge band of an *interior* ROI border so those partials do not confuse later
clustering and tracking.
"""

from dataclasses import dataclass, asdict, field
from typing import List, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.feature import peak_local_max


# --- Defaults matched to the trained checkpoint / GT-prep pipeline ---------
ROI_SIZE = 176  # Included FineLocNet input side length (px)
FILTER_SIGMA = 8  # SMAP Gaussian pre-filter sigma (px)
CUTOFF_REL = 3  # SMAP relative cutoff multiplier
MIN_DISTANCE = 5  # min bead separation (px)
BEAD_MARGIN = 30  # "edge guard": keep a bead >= this many px from any ROI
# edge so edge-clipped partial detections are avoided


@dataclass
class Roi:
    """A single ROI box in full-frame pixel coordinates.

    ``x0, y0`` is the top-left corner (col, row); the box is ``size`` square.
    ``bead_indices`` lists the detected-bead indices fully covered by this ROI.
    """

    index: int
    x0: int
    y0: int
    size: int = ROI_SIZE
    bead_indices: List[int] = field(default_factory=list)

    @property
    def x1(self) -> int:
        return self.x0 + self.size

    @property
    def y1(self) -> int:
        return self.y0 + self.size

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Roi":
        return cls(
            index=int(d["index"]),
            x0=int(d["x0"]),
            y0=int(d["y0"]),
            size=int(d.get("size", ROI_SIZE)),
            bead_indices=list(d.get("bead_indices", [])),
        )


def compute_mip(stack: np.ndarray) -> np.ndarray:
    """Maximum-intensity projection across all frames, offset-removed."""
    if stack.ndim == 2:
        mip = stack.astype(np.float64)
    else:
        mip = stack.max(axis=0).astype(np.float64)
    mip -= mip.min()
    return mip


def detect_beads_smap(
    mip_image: np.ndarray,
    filter_sigma: float = FILTER_SIGMA,
    cutoff_rel: float = CUTOFF_REL,
    min_distance: int = MIN_DISTANCE,
    roi_margin: int = 10,
) -> List[Tuple[float, float, float]]:
    """Detect bead positions on a MIP using SMAP's dynamic-cutoff peak finder.

    Returns a list of ``(x, y, intensity)`` tuples where ``x`` is the column
    and ``y`` is the row.  Mirrors ``detect_beads_smap`` from
    ``L4video_preps_smap_peakfind_v4.py`` including the brightest-bead
    min-distance deduplication fix.
    """
    img = mip_image.astype(np.float64)
    img -= img.min()

    kernel_radius = int(round(filter_sigma * 3 / 2))
    filtered = gaussian_filter(
        img, sigma=filter_sigma, truncate=kernel_radius / filter_sigma
    )

    all_maxima = peak_local_max(
        filtered, min_distance=1, threshold_abs=0, exclude_border=roi_margin
    )
    if len(all_maxima) == 0:
        return []

    max_vals = filtered[all_maxima[:, 0], all_maxima[:, 1]]

    h, w = filtered.shape
    central = filtered[roi_margin : h - roi_margin, roi_margin : w - roi_margin].ravel()
    if central.size == 0:
        central = filtered.ravel()
    mmed = np.quantile(central, 0.30)
    bg = central[central <= mmed]
    bg_mean = bg.mean() if bg.size else float(central.mean())
    bg_std = bg.std() if bg.size else float(central.std())

    top5_mean = np.sort(max_vals)[-5:].mean() if len(max_vals) >= 5 else max_vals.max()
    cutoff = bg_mean + max(2.5 * bg_std, (top5_mean - bg_mean) / 15.0)
    cutoff *= cutoff_rel

    good = max_vals > cutoff
    if not good.any():
        good = np.zeros(len(max_vals), dtype=bool)
        good[np.argmax(max_vals)] = True

    maxima = all_maxima[good]
    vals = max_vals[good]

    sort_idx = np.argsort(vals)[::-1]
    maxima = maxima[sort_idx]
    vals = vals[sort_idx]

    keep = np.ones(len(maxima), dtype=bool)
    for i in range(len(maxima)):
        if not keep[i]:
            continue
        for j in range(i + 1, len(maxima)):
            if not keep[j]:
                continue
            dist2 = float(np.sum((maxima[i] - maxima[j]) ** 2))
            if dist2 < min_distance**2:
                keep[j] = False

    maxima = maxima[keep]
    vals = vals[keep]

    results = []
    for (r, c), v in zip(maxima, vals):
        results.append((float(c), float(r), float(v)))
    return results


def _clamp_box_origin(center: float, size: int, extent: int) -> int:
    """Position a ``size`` box centred on ``center`` clamped to ``[0, extent]``."""
    x0 = int(round(center - size / 2.0))
    x0 = max(0, min(x0, extent - size))
    return x0


def plan_rois(
    beads: List[Tuple[float, float, float]],
    frame_shape: Tuple[int, int],
    roi_size: int = ROI_SIZE,
    bead_margin: int = BEAD_MARGIN,
) -> List[Roi]:
    """Greedily place ``roi_size`` boxes covering every bead without cut-offs.

    Parameters
    ----------
    beads        : list of (x, y, intensity)
    frame_shape  : (height, width) of the full frame
    roi_size     : ROI side length (px)
    bead_margin  : a bead must be at least this many px inside an ROI edge to
                   count as "covered" by that ROI.

    Returns
    -------
    list of :class:`Roi` with ``bead_indices`` populated.
    """
    H, W = int(frame_shape[0]), int(frame_shape[1])
    if roi_size >= W and roi_size >= H:
        # Frame fits in a single ROI.
        roi = Roi(
            index=0, x0=0, y0=0, size=roi_size, bead_indices=list(range(len(beads)))
        )
        return [roi]

    if not beads:
        # No beads: tile the frame so the user still sees coverage boxes.
        return _tile_frame(frame_shape, roi_size)

    xs = np.array([b[0] for b in beads], dtype=np.float64)
    ys = np.array([b[1] for b in beads], dtype=np.float64)
    intens = np.array([b[2] for b in beads], dtype=np.float64)

    # Order beads by distance from the intensity-weighted centroid so dense
    # central clusters seed ROIs first.
    wsum = float(intens.sum()) or 1.0
    cx = float((xs * intens).sum() / wsum)
    cy = float((ys * intens).sum() / wsum)
    order = np.argsort((xs - cx) ** 2 + (ys - cy) ** 2)

    covered = np.zeros(len(beads), dtype=bool)
    rois: List[Roi] = []

    for seed in order:
        if covered[seed]:
            continue

        # Position the ROI to cover as many still-uncovered beads as possible
        # while keeping the seed whole.  Candidate origins are chosen so the
        # ROI's "safe" inner region (margin-inset) brackets clusters of beads
        # near the seed; we then pick the origin covering the most beads.
        x0, y0 = _best_roi_origin(seed, xs, ys, covered, W, H, roi_size, bead_margin)

        # Mark every bead that fits fully (with margin) inside this ROI.
        member = []
        for bi in range(len(beads)):
            if covered[bi]:
                continue
            if (
                x0 + bead_margin <= xs[bi] <= x0 + roi_size - bead_margin
                and y0 + bead_margin <= ys[bi] <= y0 + roi_size - bead_margin
            ):
                member.append(bi)

        # The seed must always be a member; if the margin pushed it out
        # (bead near frame border), fall back to a no-margin containment test.
        if seed not in member:
            member = [
                bi
                for bi in range(len(beads))
                if not covered[bi]
                and x0 <= xs[bi] <= x0 + roi_size
                and y0 <= ys[bi] <= y0 + roi_size
            ]

        for bi in member:
            covered[bi] = True
        rois.append(
            Roi(index=len(rois), x0=x0, y0=y0, size=roi_size, bead_indices=member)
        )

    return rois


def _best_roi_origin(
    seed: int,
    xs: np.ndarray,
    ys: np.ndarray,
    covered: np.ndarray,
    W: int,
    H: int,
    roi_size: int,
    bead_margin: int,
) -> Tuple[int, int]:
    """Choose a box origin covering the seed plus the most nearby beads.

    Tries a few candidate origins that shift the box around the seed (centred,
    and biased toward each nearby uncovered bead) and returns the origin whose
    margin-inset region contains the most uncovered beads.  Ties prefer the box
    that keeps the seed closest to centre.
    """
    sx, sy = float(xs[seed]), float(ys[seed])

    # Collect uncovered beads within reach of a single ROI from the seed.
    reach = roi_size - 2 * bead_margin
    near = [
        bi
        for bi in range(len(xs))
        if not covered[bi] and abs(xs[bi] - sx) <= reach and abs(ys[bi] - sy) <= reach
    ]

    # Candidate box centres: seed-centred, and the centroid of seed+each near
    # bead pair (encourages grouping two beads in one ROI).
    candidate_centres = [(sx, sy)]
    for bi in near:
        candidate_centres.append(((sx + xs[bi]) / 2.0, (sy + ys[bi]) / 2.0))

    best = None
    for ccx, ccy in candidate_centres:
        x0 = _clamp_box_origin(ccx, roi_size, W)
        y0 = _clamp_box_origin(ccy, roi_size, H)
        # Seed must stay whole inside this candidate (with margin if possible).
        if not (x0 <= sx <= x0 + roi_size and y0 <= sy <= y0 + roi_size):
            continue
        n_cov = 0
        for bi in near:
            if (
                x0 + bead_margin <= xs[bi] <= x0 + roi_size - bead_margin
                and y0 + bead_margin <= ys[bi] <= y0 + roi_size - bead_margin
            ):
                n_cov += 1
        # Distance of seed from box centre (smaller is better for tie-break).
        seed_off = (sx - (x0 + roi_size / 2.0)) ** 2 + (sy - (y0 + roi_size / 2.0)) ** 2
        score = (n_cov, -seed_off)
        if best is None or score > best[0]:
            best = (score, x0, y0)

    if best is None:
        # Fallback: seed-centred clamp.
        return _clamp_box_origin(sx, roi_size, W), _clamp_box_origin(sy, roi_size, H)
    return best[1], best[2]


def _tile_frame(frame_shape: Tuple[int, int], roi_size: int) -> List[Roi]:
    """Tile a frame with non-overlapping ROIs (used when no beads detected)."""
    H, W = int(frame_shape[0]), int(frame_shape[1])
    rois: List[Roi] = []
    n_x = max(1, int(np.ceil(W / roi_size)))
    n_y = max(1, int(np.ceil(H / roi_size)))
    idx = 0
    for iy in range(n_y):
        for ix in range(n_x):
            x0 = min(ix * roi_size, max(0, W - roi_size))
            y0 = min(iy * roi_size, max(0, H - roi_size))
            rois.append(Roi(index=idx, x0=x0, y0=y0, size=roi_size))
            idx += 1
    return rois


def plan_rois_for_stack(
    stack: np.ndarray,
    roi_size: int = ROI_SIZE,
    bead_margin: int = BEAD_MARGIN,
    cutoff_rel: float = CUTOFF_REL,
    filter_sigma: float = FILTER_SIGMA,
    min_distance: int = MIN_DISTANCE,
) -> Tuple[List[Roi], List[Tuple[float, float, float]], np.ndarray]:
    """Convenience wrapper: MIP -> detect beads -> plan ROIs.

    ``cutoff_rel`` controls bead-detection sensitivity: it multiplies the
    dynamic intensity cutoff, so *lower* values detect more (dimmer) beads.
    Returns ``(rois, beads, mip)``.
    """
    mip = compute_mip(stack)
    beads = detect_beads_smap(
        mip, filter_sigma=filter_sigma, cutoff_rel=cutoff_rel, min_distance=min_distance
    )
    frame_shape = stack.shape[1:] if stack.ndim == 3 else stack.shape
    rois = plan_rois(beads, frame_shape, roi_size=roi_size, bead_margin=bead_margin)
    return rois, beads, mip
