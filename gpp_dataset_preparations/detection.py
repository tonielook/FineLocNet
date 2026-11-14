"""Essential SMAP-style detection with the established 704px/4x4 geometry."""
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_laplace
from skimage.feature import peak_local_max

ZFIT_ZFIX_MAX_SHIFT_NM = 750.0

TARGET_ROI_SIZE = 704        # centred square ROI cut from each 1000x1000 frame
GRID_N         = 4           # grid dimension (4 → 4x4 = 16 parts)
PART_SIZE      = TARGET_ROI_SIZE // GRID_N
FIXED_CANDIDATE_INNER_RADIUS = 12
FIXED_CANDIDATE_BG_INNER_RADIUS = 16
FIXED_CANDIDATE_BG_OUTER_RADIUS = 23
FIXED_CANDIDATE_MIN_LOCAL_SNR = 8.0
FIXED_CANDIDATE_MIN_HIGHPASS_SNR = 4.0
FIXED_CANDIDATE_TILE_PADDING = 30
FILTER_SIGMA   = 8           # Gaussian pre-filter sigma (px) — SMAP 'Filter size'
CUTOFF_REL     = 2           # relative cutoff multiplier — SMAP 'Relative cutoff'
MIN_DISTANCE   = 5           # minimum bead separation (px) — SMAP 'Minimum distance'
ZFIT_ZFIX_PSF_SIZE = 99
CONSENSUS_HALF_WINDOW_FRAMES = 40
CONSENSUS_AGGREGATION = "mean"
CONSENSUS_CORRELATION_MIN = 0.75
CONSENSUS_DEPTH_CORRELATION_MIN = 0.75
CONSENSUS_RRSE_MAX = 0.45
CONSENSUS_MIN_INLIERS = 3
HELDOUT_ZFIT_MIN_CORR = 0.85
HELDOUT_ZFIT_MAX_MEDIAN_ERR_NM = 150.0
HELDOUT_ZFIT_MAX_P90_ERR_NM = 400.0
HELDOUT_ZFIT_SLOPE_RANGE = (0.75, 1.20)
HELDOUT_ZFIT_MIN_SPEARMAN = 0.99
HELDOUT_ZFIT_MIN_PASS_FRACTION = 0.80
RING_LOG_SIGMA     = 3        # LoG sigma (px) — should match lobe size (~3-5 px)
RING_SMOOTH_SIGMA  = 1        # light pre-smoothing before LoG (noise suppression)
RING_ZOOM_HALF     = 30       # half-size of ROI around each SMAP bead (px)
RING_LOBE_MIN_DIST = 1        # min distance between detected lobes (px) — low to find both lobes
RING_LOBE_THRESHOLD_REL = 0.2 # LoG lobe detection sensitivity: relative threshold for peak_local_max.
RING_PAIR_MAX_DIST = 20       # max distance to pair two lobes as one ring (px) — ~ring diameter
RING_PAIR_ANGLE_TOL = 12      # max deviation from vertical (degrees) for lobe pairing;
RING_DEDUP_DIST    = 5       # global deduplication distance between bead centres (px)
FINAL_DEDUP_DIST   = 4        # final safety dedup: no two GT beads within this distance (px)
RING_GROUP_DIST    = 50       # SMAP beads closer than this share a merged ROI (px)

def centered_crop_bounds(image_shape, target_size=TARGET_ROI_SIZE):
    """Return row/column bounds for an exact centered square crop."""
    height, width = image_shape[-2:]
    if target_size <= 0 or target_size % GRID_N != 0:
        raise ValueError(f"target_size must be positive and divisible by {GRID_N}: {target_size}")
    if height < target_size or width < target_size:
        raise ValueError(
            f"image {height}x{width} is smaller than target ROI {target_size}x{target_size}"
        )
    row_start = (height - target_size) // 2
    col_start = (width - target_size) // 2
    return row_start, row_start + target_size, col_start, col_start + target_size



def compute_tile_stack_normalization_stats(stack):
    """Compute one mean/std over all z planes for each static 176x176 tile."""
    stack = np.asarray(stack)
    if stack.ndim != 3:
        raise ValueError(f"Expected stack [z,y,x], got shape {stack.shape}")
    crop_row_start, crop_row_end, crop_col_start, crop_col_end = (
        centered_crop_bounds(stack.shape)
    )
    centered_stack = stack[
        :, crop_row_start:crop_row_end, crop_col_start:crop_col_end
    ]
    stats = {}
    for part_row in range(GRID_N):
        for part_col in range(GRID_N):
            row_start = part_row * PART_SIZE
            row_end = row_start + PART_SIZE
            col_start = part_col * PART_SIZE
            col_end = col_start + PART_SIZE
            tile_stack = centered_stack[:, row_start:row_end, col_start:col_end]
            part_num = part_row * GRID_N + part_col + 1
            mean = float(np.mean(tile_stack, dtype=np.float64))
            std = float(np.std(tile_stack, dtype=np.float64))
            if std < 1e-9:
                std = 1.0
            stats[part_num] = {
                'part_num': part_num,
                'part_label': f'P{part_num:02d}',
                'part_row': part_row + 1,
                'part_col': part_col + 1,
                'mean': mean,
                'std': std,
                'n_frames': int(stack.shape[0]),
                'n_pixels': int(tile_stack.size),
            }
    return stats



def score_fixed_cell_candidates(roi_mip, candidates):
    """Score SMAP candidates against local cell background and return accepted peaks."""
    roi_mip = np.asarray(roi_mip, dtype=np.float64)
    accepted = []
    metrics = []
    patch_half = FIXED_CANDIDATE_BG_OUTER_RADIUS + 1
    for candidate_index, (x_pos, y_pos, intensity) in enumerate(candidates):
        col = int(round(x_pos))
        row = int(round(y_pos))
        row_start = max(0, row - patch_half)
        row_end = min(roi_mip.shape[0], row + patch_half + 1)
        col_start = max(0, col - patch_half)
        col_end = min(roi_mip.shape[1], col + patch_half + 1)
        patch = roi_mip[row_start:row_end, col_start:col_end]
        yy, xx = np.mgrid[row_start:row_end, col_start:col_end]
        radius = np.sqrt((xx - x_pos) ** 2 + (yy - y_pos) ** 2)
        signal_pixels = patch[radius <= FIXED_CANDIDATE_INNER_RADIUS]
        background_pixels = patch[
            (radius >= FIXED_CANDIDATE_BG_INNER_RADIUS)
            & (radius <= FIXED_CANDIDATE_BG_OUTER_RADIUS)
        ]
        if signal_pixels.size == 0 or background_pixels.size < 20:
            local_snr = 0.0
            highpass_snr = 0.0
            signal_over_background = 0.0
            background_median = float(np.median(patch))
            background_noise = 0.0
        else:
            background_median = float(np.median(background_pixels))
            background_noise = 1.4826 * float(
                np.median(np.abs(background_pixels - background_median)))
            signal_over_background = float(
                np.percentile(signal_pixels, 99.0) - background_median
            )
            if background_noise < 1.0:
                local_snr = 0.0
                highpass_snr = 0.0
            else:
                local_snr = signal_over_background / background_noise
                highpass = (
                    gaussian_filter(patch, sigma=1.2)
                    - gaussian_filter(patch, sigma=7.0)
                )
                highpass_snr = float(np.max(highpass)) / background_noise

        passes_local = local_snr >= FIXED_CANDIDATE_MIN_LOCAL_SNR
        passes_highpass = highpass_snr >= FIXED_CANDIDATE_MIN_HIGHPASS_SNR
        is_accepted = bool(passes_local and passes_highpass)
        if is_accepted:
            accepted.append((x_pos, y_pos, intensity))
        metrics.append({
            'candidate_index': int(candidate_index),
            'x_roi': float(x_pos),
            'y_roi': float(y_pos),
            'smap_intensity': float(intensity),
            'local_snr': float(local_snr),
            'highpass_snr': float(highpass_snr),
            'signal_over_background': float(signal_over_background),
            'background_median': float(background_median),
            'background_noise_mad': float(background_noise),
            'accepted': int(is_accepted),
            'rejection_reason': (
                'accepted' if is_accepted else
                'local_and_highpass_snr' if not passes_local and not passes_highpass else
                'local_snr' if not passes_local else 'highpass_snr'
            ),
        })
    return accepted, metrics



def detect_and_refine_center_roi(mip_image, tile_stats=None):
    """Detect per tile, refine in the centered ROI, and return full coordinates."""
    row_start, row_end, col_start, col_end = centered_crop_bounds(mip_image.shape)
    roi_mip = mip_image[row_start:row_end, col_start:col_end]
    candidate_metrics = []
    accepted_candidates = []
    for part_row in range(GRID_N):
        for part_col in range(GRID_N):
            part_num = part_row * GRID_N + part_col + 1
            core_row_start = part_row * PART_SIZE
            core_row_end = core_row_start + PART_SIZE
            core_col_start = part_col * PART_SIZE
            core_col_end = core_col_start + PART_SIZE
            patch_row_start = max(0, core_row_start - FIXED_CANDIDATE_TILE_PADDING)
            patch_row_end = min(
                TARGET_ROI_SIZE, core_row_end + FIXED_CANDIDATE_TILE_PADDING)
            patch_col_start = max(0, core_col_start - FIXED_CANDIDATE_TILE_PADDING)
            patch_col_end = min(
                TARGET_ROI_SIZE, core_col_end + FIXED_CANDIDATE_TILE_PADDING)
            patch = roi_mip[
                patch_row_start:patch_row_end,
                patch_col_start:patch_col_end,
            ]
            patch_candidates = detect_beads_smap(patch)
            _, patch_metrics = score_fixed_cell_candidates(
                patch, patch_candidates)
            for metric in patch_metrics:
                x_roi = float(metric['x_roi']) + patch_col_start
                y_roi = float(metric['y_roi']) + patch_row_start
                if not (
                    core_col_start <= x_roi < core_col_end
                    and core_row_start <= y_roi < core_row_end
                ):
                    continue
                metric = dict(metric)
                metric['candidate_index'] = len(candidate_metrics)
                metric['part_num'] = int(part_num)
                metric['part_label'] = f'P{part_num:02d}'
                metric['part_row'] = int(part_row + 1)
                metric['part_col'] = int(part_col + 1)
                metric['x_roi'] = x_roi
                metric['y_roi'] = y_roi
                metric['x_full'] = x_roi + col_start
                metric['y_full'] = y_roi + row_start
                if tile_stats is not None:
                    norm_stats = tile_stats[part_num]
                    metric['roi_stack_mean'] = float(norm_stats['mean'])
                    metric['roi_stack_std'] = float(norm_stats['std'])
                else:
                    metric['roi_stack_mean'] = 0.0
                    metric['roi_stack_std'] = 1.0
                metric['flux_roi_normalized'] = (
                    float(metric['signal_over_background'])
                    / max(float(metric['roi_stack_std']), 1e-9)
                )
                candidate_metrics.append(metric)
                if metric['accepted']:
                    accepted_candidates.append(metric)

    # A source on a tile boundary may be proposed by neighboring padded
    # searches. Keep the strongest local-contrast proposal once.
    accepted_candidates.sort(
        key=lambda row: float(row['flux_roi_normalized']), reverse=True)
    deduplicated = []
    for metric in accepted_candidates:
        duplicate = any(
            (metric['x_roi'] - kept['x_roi']) ** 2
            + (metric['y_roi'] - kept['y_roi']) ** 2 < MIN_DISTANCE ** 2
            for kept in deduplicated
        )
        if duplicate:
            metric['accepted'] = 0
            metric['rejection_reason'] = 'cross_tile_dedup'
            continue
        deduplicated.append(metric)

    deduplicated.sort(key=lambda row: int(row['candidate_index']))
    smap_local = []
    for accepted_index, metric in enumerate(deduplicated):
        metric['accepted_index'] = int(accepted_index)
        smap_local.append((
            float(metric['x_roi']),
            float(metric['y_roi']),
            float(metric['flux_roi_normalized']),
        ))
    if not smap_local:
        return [], [], [], candidate_metrics

    refined_local, ring_info = refine_beads_ring_centre(roi_mip, smap_local)
    smap_global = [
        (round(x_pos + col_start, 4), round(y_pos + row_start, 4), intensity)
        for x_pos, y_pos, intensity in smap_local
    ]
    refined_global = []
    for x_pos, y_pos, _intensity, smap_index in refined_local:
        parent_metric = deduplicated[int(smap_index)]
        child_metrics = score_fixed_cell_candidates(
            roi_mip,
            [(float(x_pos), float(y_pos),
              float(parent_metric['smap_intensity']))],
        )[1]
        child_signal = (
            float(child_metrics[0]['signal_over_background'])
            if child_metrics else 0.0
        )
        child_part_col = int(np.clip(
            float(x_pos) // PART_SIZE, 0, GRID_N - 1))
        child_part_row = int(np.clip(
            float(y_pos) // PART_SIZE, 0, GRID_N - 1))
        child_part_num = child_part_row * GRID_N + child_part_col + 1
        child_std = (
            float(tile_stats[child_part_num]['std'])
            if tile_stats is not None else 1.0
        )
        child_flux = max(0.0, child_signal / max(child_std, 1e-9))
        refined_global.append((
            round(x_pos + col_start, 4),
            round(y_pos + row_start, 4),
            child_flux,
            int(smap_index),
        ))

    for entry in ring_info:
        if entry is None:
            continue
        x_pos, y_pos, intensity = entry['smap_bead']
        entry['smap_bead'] = (x_pos + col_start, y_pos + row_start, intensity)
        entry['roi_r1'] += row_start
        entry['roi_r2'] += row_start
        entry['roi_c1'] += col_start
        entry['roi_c2'] += col_start
        entry['sub_beads'] = [
            (x_pos + col_start, y_pos + row_start, intensity)
            for x_pos, y_pos, intensity in entry['sub_beads']
        ]
    return smap_global, refined_global, ring_info, candidate_metrics



def detect_beads_smap(mip_image,
                      filter_sigma=FILTER_SIGMA,
                      cutoff_rel=CUTOFF_REL,
                      min_distance=MIN_DISTANCE,
                      roi_margin=10):
    """
    Detect bead positions from a Maximum Intensity Projection image using the
    algorithm from SMAP's images2beads_globalfit.m.

    Parameters
    ----------
    mip_image    : 2-D ndarray  — MIP across all frames
    filter_sigma : float        — Gaussian pre-filter sigma in pixels (default 8)
    cutoff_rel   : float        — multiplier on the dynamic cutoff (default 2)
    min_distance : int          — minimum pixel separation between beads (default 10)
    roi_margin   : int          — ignore beads within this many pixels of the border

    Returns
    -------
    list of (x, y, intensity) tuples  — bead centre coordinates (x = col, y = row)

    Notes
    -----
    v2 fix: min-distance deduplication now keeps the BRIGHTER bead when two
    candidates are closer than min_distance, instead of removing both.
    Candidates are processed in descending intensity order so that a bright
    bead is never suppressed by a dimmer neighbour processed earlier.
    """
    img = mip_image.astype(np.float64)
    img -= img.min()                          # remove offset (SMAP line 73)

    # Gaussian pre-filter
    kernel_radius = int(round(filter_sigma * 3 / 2))
    filtered = gaussian_filter(img, sigma=filter_sigma,
                               truncate=kernel_radius / filter_sigma)

    # Find all local maxima (equivalent to maximumfindcall)
    all_maxima = peak_local_max(filtered, min_distance=1, threshold_abs=0,
                                exclude_border=roi_margin)
    if len(all_maxima) == 0:
        return []

    max_vals = filtered[all_maxima[:, 0], all_maxima[:, 1]]

    # Dynamic cutoff (SMAP lines 93-104)
    h, w = filtered.shape
    r1 = slice(roi_margin, h - roi_margin)
    r2 = slice(roi_margin, w - roi_margin)
    central = filtered[r1, r2].ravel()
    mmed    = np.quantile(central, 0.30)
    bg      = central[central <= mmed]
    bg_mean = bg.mean()
    bg_std  = bg.std()

    # top-5 mean of detected maxima
    top5_mean = np.sort(max_vals)[-5:].mean() if len(max_vals) >= 5 else max_vals.max()

    cutoff  = bg_mean + max(2.5 * bg_std, (top5_mean - bg_mean) / 15.0)
    cutoff *= cutoff_rel

    # Apply cutoff
    good = max_vals > cutoff
    if not good.any():
        # fallback: keep the single brightest
        good = np.zeros(len(max_vals), dtype=bool)
        good[np.argmax(max_vals)] = True

    maxima = all_maxima[good]
    vals   = max_vals[good]

    # -----------------------------------------------------------------------
    # Remove beads closer than min_distance — FIXED in v2
    # -----------------------------------------------------------------------
    # Sort candidates by intensity descending so that the brightest bead is
    # processed first and never suppressed by a dimmer neighbour.
    sort_idx = np.argsort(vals)[::-1]
    maxima   = maxima[sort_idx]
    vals     = vals[sort_idx]

    keep = np.ones(len(maxima), dtype=bool)
    for i in range(len(maxima)):
        if not keep[i]:
            continue
        for j in range(i + 1, len(maxima)):
            if not keep[j]:
                continue
            dist2 = float(np.sum((maxima[i] - maxima[j]) ** 2))
            if dist2 < min_distance ** 2:
                # FIX: keep the brighter one (i is always brighter because we
                # sorted descending), remove the dimmer one (j).
                # v1 bug: both i and j were removed.
                keep[j] = False

    maxima = maxima[keep]
    vals   = vals[keep]

    # Sub-pixel refinement: parabolic interpolation along each axis.
    # For a Gaussian-like peak at integer position p with neighbours f(p±1):
    #   sub_p = p + 0.5 * (f(p-1) - f(p+1)) / (f(p-1) - 2*f(p) + f(p+1))
    # This is the exact vertex of the parabola through the three points,
    # and is more accurate than centroid for Gaussian peaks.
    # peak_local_max returns integer (row, col); unpack as r=row=y, c=col=x.
    # Return as (x=col, y=row, intensity) — coordinates to 4 decimal places.
    H_f, W_f = filtered.shape
    results = []
    for (r, c), v in zip(maxima, vals):
        # Parabolic interpolation along row axis (y)
        if 0 < r < H_f - 1:
            fm1 = filtered[r - 1, c]
            f0  = filtered[r,     c]
            fp1 = filtered[r + 1, c]
            denom_r = fm1 - 2.0 * f0 + fp1
            sub_r = float(r) + (0.5 * (fm1 - fp1) / denom_r if abs(denom_r) > 1e-12 else 0.0)
        else:
            sub_r = float(r)
        # Parabolic interpolation along col axis (x)
        if 0 < c < W_f - 1:
            fm1 = filtered[r, c - 1]
            f0  = filtered[r, c    ]
            fp1 = filtered[r, c + 1]
            denom_c = fm1 - 2.0 * f0 + fp1
            sub_c = float(c) + (0.5 * (fm1 - fp1) / denom_c if abs(denom_c) > 1e-12 else 0.0)
        else:
            sub_c = float(c)
        results.append((round(sub_c, 4), round(sub_r, 4), round(float(v), 4)))
    return results



def _group_nearby_beads(beads, group_dist):
    """
    Group SMAP beads whose ROIs would overlap significantly.

    Uses single-linkage clustering: two beads are in the same group if
    they are within group_dist of each other (transitively).

    Parameters
    ----------
    beads      : list of (x, y, intensity)
    group_dist : float — maximum distance to link two beads

    Returns
    -------
    list of lists of int — each inner list contains SMAP indices in one group
    """
    n = len(beads)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    for i in range(n):
        for j in range(i + 1, n):
            dx = beads[i][0] - beads[j][0]
            dy = beads[i][1] - beads[j][1]
            if dx * dx + dy * dy < group_dist ** 2:
                union(i, j)

    groups = {}
    for i in range(n):
        r = find(i)
        groups.setdefault(r, []).append(i)

    return list(groups.values())



def refine_beads_ring_centre(mip_image, beads,
                             zoom_half=RING_ZOOM_HALF,
                             log_sigma=RING_LOG_SIGMA,
                             smooth_sigma=RING_SMOOTH_SIGMA,
                             lobe_min_dist=RING_LOBE_MIN_DIST,
                             lobe_threshold_rel=RING_LOBE_THRESHOLD_REL,
                             pair_max_dist=RING_PAIR_MAX_DIST,
                             pair_angle_tol=RING_PAIR_ANGLE_TOL,
                             dedup_distance=RING_DEDUP_DIST,
                             group_dist=RING_GROUP_DIST):
    """
    Refine / split merged beads by detecting ring-lobe pairs in the MIP
    and computing the midpoint of each pair as the true bead centre.

    The PSF is a ring/donut shape: the bead centre is at the DARK centre
    of the ring, flanked by two bright lobes (top/bottom of the ring).
    The SMAP Gaussian-filter + peak detection finds the centroid of the
    merged bright blob, which works for isolated beads but merges two
    close beads into one.

    Strategy
    --------
    1. Group nearby SMAP beads whose ROIs would overlap (within group_dist).
       Each group shares a single merged ROI so the LoG sees all lobes at
       once, avoiding duplicate detections from overlapping per-bead ROIs.
    2. For each group, crop a merged ROI from the raw MIP.
    3. Apply light Gaussian smoothing (noise suppression).
    4. Compute LoG — bright lobes become strong positive peaks in -LoG.
    5. Find ALL bright-lobe peaks (low min_distance to get both lobes
       of each ring).
    6. Pair lobes using midpoint-darkness scoring **with angle constraint**:
       for each candidate pair within pair_max_dist whose connecting line
       is within pair_angle_tol degrees of vertical, compute the smoothed
       intensity at the midpoint.  A correct pair (two lobes of the same
       ring) has a DARK midpoint (ring centre), so lower score = better
       pairing.  Pairs whose connecting line is too far from vertical
       (e.g. horizontal) are rejected — they likely connect lobes from
       different beads.  Greedy matching picks the darkest-midpoint pair
       first.
    6b. **Unpaired lobe handling**:
       - If the entire group has only 1 lobe detected (no pairing possible),
         fall back to the SMAP position (more reliable centre estimate).
       - If ≥2 lobes were detected and at least one pair was found, use
         only the paired midpoints as bead centres.  Leftover unpaired
         lobes are IGNORED — they are likely noise or partial rings from
         a bead whose partner lobe was not detected.
       - If ≥2 lobes were detected but NO pairs were found (all rejected
         by angle/distance constraints), fall back to SMAP positions.
    7. Assign each detected centre to the nearest SMAP parent for smap_idx.
    8. Global deduplication across all groups.

    Parameters
    ----------
    mip_image      : 2-D ndarray  — raw (offset-removed) MIP
    beads          : list of (x, y, intensity) from detect_beads_smap
    zoom_half      : int   — half-size of local ROI (px)
    log_sigma      : float — LoG sigma (should match lobe size, ~3-5 px)
    smooth_sigma   : float — pre-smoothing sigma (noise suppression)
    lobe_min_dist      : int   — min distance between detected lobes (px)
    lobe_threshold_rel : float — relative threshold for lobe detection (0.0–1.0);
                                 lower = more sensitive (finds weaker lobes)
    pair_max_dist  : int   — max distance to pair two lobes as one ring (px)
    pair_angle_tol : float — max deviation from vertical in degrees (default 30);
                             pairs whose connecting line deviates more than this
                             from vertical are rejected as cross-bead pairs.
    dedup_distance : int   — global deduplication distance (px)
    group_dist     : int   — SMAP beads closer than this share a merged ROI (px)

    Returns
    -------
    refined_beads : list of (x, y, intensity, smap_idx)  — may be longer than input
    ring_info     : list of dicts, one per input SMAP bead, each with:
        'smap_bead'   : (x, y, intensity) — original SMAP detection
        'roi_r1/r2/c1/c2' : ROI bounds in full-image coords
        'crop_raw'    : 2-D ndarray — raw MIP crop
        'crop_smooth' : 2-D ndarray — smoothed crop
        'log_response': 2-D ndarray — -LoG response (peaks = bright lobes)
        'lobes'       : list of (local_x, local_y) — detected lobe positions
        'lobe_pairs'  : list of (i, j) — paired lobe indices
        'unpaired_lobes' : list of int — unpaired lobe indices
        'sub_beads'   : list of (x, y, intensity) in full-image coords
        'n_found'     : int — number of bead centres found
    """
    img = mip_image.astype(np.float64)
    H, W = img.shape
    all_candidates = []   # (gx, gy, intensity, smap_idx)

    # Initialise ring_info for each SMAP bead (will be filled per-group)
    ring_info = [None] * len(beads)

    # ---- Group nearby SMAP beads ----
    groups = _group_nearby_beads(beads, group_dist)
    n_groups = len(groups)
    n_multi = sum(1 for g in groups if len(g) > 1)
    if n_multi > 0:
        print(f"    Grouped {len(beads)} SMAP beads into {n_groups} groups "
              f"({n_multi} multi-bead groups)")

    for group_indices in groups:
        # Compute merged ROI that covers all beads in this group
        group_beads = [(beads[si], si) for si in group_indices]

        # ROI bounds: union of all per-bead ROIs.
        # b[0] = x = col, b[1] = y = row.
        # r1/r2 are row (y) bounds; c1/c2 are col (x) bounds.
        # Use int() (floor/truncation) for ROI bounds — consistent with .bak
        # behaviour where detect_beads_smap returned int coords.  Using
        # int(round()) can shift the crop by 1 px and cut off edge lobes.
        all_bx = [int(b[0]) for b, _ in group_beads]   # col coords (floor)
        all_by = [int(b[1]) for b, _ in group_beads]   # row coords (floor)
        r1 = max(0, min(all_by) - zoom_half)   # row start (y_min - margin)
        r2 = min(H, max(all_by) + zoom_half + 1)  # row end
        c1 = max(0, min(all_bx) - zoom_half)   # col start (x_min - margin)
        c2 = min(W, max(all_bx) + zoom_half + 1)  # col end

        crop_raw = img[r1:r2, c1:c2].copy()

        # Light pre-smoothing
        crop_smooth = gaussian_filter(crop_raw, sigma=smooth_sigma)

        # LoG
        log_raw = gaussian_laplace(crop_smooth, sigma=log_sigma)
        neg_log = -log_raw   # bright lobes become positive peaks

        # Find ALL bright-lobe peaks.
        # threshold_rel controls sensitivity: lower = finds weaker lobes.
        # Controlled by RING_LOBE_THRESHOLD_REL at the top of the script.
        margin = 2
        lobe_peaks = peak_local_max(neg_log, min_distance=lobe_min_dist,
                                    threshold_rel=lobe_threshold_rel,
                                    exclude_border=margin)

        # peak_local_max returns (row, col); unpack as ly=row=y, lx=col=x.
        # Apply parabolic interpolation on the -LoG response for sub-pixel lobe positions.
        # lobes_local stores (x=col, y=row) as floats — consistent with bead convention.
        neg_log_H, neg_log_W = neg_log.shape
        lobes_local = []
        for (ly_int, lx_int) in lobe_peaks:
            # Parabolic interpolation along row axis (y)
            if 0 < ly_int < neg_log_H - 1:
                fm1_r = neg_log[ly_int - 1, lx_int]
                f0_r  = neg_log[ly_int,     lx_int]
                fp1_r = neg_log[ly_int + 1, lx_int]
                denom_r = fm1_r - 2.0 * f0_r + fp1_r
                sub_ly = float(ly_int) + (0.5 * (fm1_r - fp1_r) / denom_r
                                          if abs(denom_r) > 1e-12 else 0.0)
            else:
                sub_ly = float(ly_int)
            # Parabolic interpolation along col axis (x)
            if 0 < lx_int < neg_log_W - 1:
                fm1_c = neg_log[ly_int, lx_int - 1]
                f0_c  = neg_log[ly_int, lx_int    ]
                fp1_c = neg_log[ly_int, lx_int + 1]
                denom_c = fm1_c - 2.0 * f0_c + fp1_c
                sub_lx = float(lx_int) + (0.5 * (fm1_c - fp1_c) / denom_c
                                          if abs(denom_c) > 1e-12 else 0.0)
            else:
                sub_lx = float(lx_int)
            lobes_local.append((sub_lx, sub_ly))   # (x=col, y=row) sub-pixel

        # ---- Pair lobes → bead centres (midpoints) ----
        sub_beads = []
        lobe_pairs = []
        unpaired_lobes = []

        if len(lobes_local) == 0:
            # No lobes found — keep original SMAP beads
            for (bx, by, bval), si in group_beads:
                sub_beads.append((bx, by, bval))
        elif len(lobes_local) == 1:
            # Single lobe — only one side of the ring detected (e.g. at
            # the edge of the ROI).  The lobe position is NOT the bead
            # centre; fall back to the SMAP position which is a better
            # estimate of the true centre from the Gaussian-filtered MIP.
            unpaired_lobes = [0]
            for (bx, by, bval), si in group_beads:
                sub_beads.append((bx, by, bval))
                print(f"    Single-lobe fallback S{si}: using SMAP pos "
                      f"({bx},{by}) instead of lobe ({c1+lobes_local[0][0]},"
                      f"{r1+lobes_local[0][1]})")
        else:
            # Multiple lobes — pair by midpoint darkness WITH angle constraint
            # lobe_arr[:, 0] = x = col,  lobe_arr[:, 1] = y = row
            lobe_arr = np.array(lobes_local, dtype=np.float64)  # (N, 2) — (x=col, y=row)
            n_lobes = len(lobe_arr)
            paired = [False] * n_lobes

            # Angle tolerance: convert degrees to radians for comparison.
            # "Vertical" means the line connecting two lobes is along the
            # y-axis (dy >> dx).  The angle from vertical is
            # atan2(|dx|, |dy|); we reject pairs where this exceeds the
            # tolerance.
            angle_tol_rad = np.deg2rad(pair_angle_tol)

            # Build candidate pair list with scores
            candidates = []   # (score, dist, angle_from_vert, i, j)
            ch, cw = crop_smooth.shape[:2]
            for i in range(n_lobes):
                for j in range(i + 1, n_lobes):
                    dx = lobe_arr[i, 0] - lobe_arr[j, 0]   # col difference (x)
                    dy = lobe_arr[i, 1] - lobe_arr[j, 1]   # row difference (y)
                    d = np.sqrt(dx * dx + dy * dy)
                    if d > pair_max_dist:
                        continue
                    if d < 1e-6:
                        continue  # degenerate: same point

                    # Angle from vertical: atan2(|dx|, |dy|)
                    # Vertical → 0°, horizontal → 90°
                    angle_from_vert = np.arctan2(abs(dx), abs(dy))
                    if angle_from_vert > angle_tol_rad:
                        # Reject: pair is too far from vertical (e.g. horizontal)
                        continue

                    # Midpoint in local coords: mx=col, my=row
                    mx = (lobe_arr[i, 0] + lobe_arr[j, 0]) / 2.0   # local col (x)
                    my = (lobe_arr[i, 1] + lobe_arr[j, 1]) / 2.0   # local row (y)
                    mx_int = max(0, min(cw - 1, int(round(mx))))    # clamp col
                    my_int = max(0, min(ch - 1, int(round(my))))    # clamp row
                    # Score: smoothed intensity at midpoint (dark centre = low)
                    # crop_smooth[row, col] = crop_smooth[my_int, mx_int]
                    mid_val = float(crop_smooth[my_int, mx_int])
                    candidates.append((mid_val, d, np.degrees(angle_from_vert),
                                       i, j))

            # Sort by midpoint brightness (ascending = darkest first = best)
            candidates.sort(key=lambda t: t[0])

            # Greedy pairing: pick the darkest-midpoint pair first
            for mid_val, d, angle_deg, i, j in candidates:
                if paired[i] or paired[j]:
                    continue
                paired[i] = True
                paired[j] = True
                lobe_pairs.append((i, j))
                mid_x = (lobe_arr[i, 0] + lobe_arr[j, 0]) / 2.0   # local col (x)
                mid_y = (lobe_arr[i, 1] + lobe_arr[j, 1]) / 2.0   # local row (y)
                # Global coords: gx = x = col, gy = y = row — stored to 4 dp
                gx = round(c1 + mid_x, 4)   # global col (x), 4 decimal places
                gy = round(r1 + mid_y, 4)   # global row (y), 4 decimal places
                cy_clamp = max(0, min(ch - 1, int(round(mid_y))))   # row clamp
                cx_clamp = max(0, min(cw - 1, int(round(mid_x))))   # col clamp
                # crop_smooth[row, col] = crop_smooth[cy_clamp, cx_clamp]
                intensity = round(float(crop_smooth[cy_clamp, cx_clamp]), 4)
                sub_beads.append((gx, gy, intensity))
                print(f"    Paired lobes ({i},{j}): angle={angle_deg:.1f}° "
                      f"dist={d:.1f}px → centre ({gx},{gy})")

            # Collect unpaired lobe indices for visualization.
            for i in range(n_lobes):
                if not paired[i]:
                    unpaired_lobes.append(i)

            # Unpaired lobe handling:
            # - If pairs were found: ignore unpaired lobes (they are partial
            #   rings whose partner was not detected; adding them would create
            #   spurious bead centres).
            # - If NO pairs were found at all (all rejected by angle/distance):
            #   fall back to SMAP positions for all SMAP beads in this group.
            if lobe_pairs:
                # Pairs exist → unpaired lobes are silently dropped
                for ui in unpaired_lobes:
                    gx_u = round(c1 + lobe_arr[ui, 0], 4)
                    gy_u = round(r1 + lobe_arr[ui, 1], 4)
                    print(f"    Unpaired lobe {ui} at ({gx_u},{gy_u}) ignored "
                          f"(pairs already found in this group)")
            else:
                # No pairs at all → fall back to SMAP positions
                for (bx, by, bval), si in group_beads:
                    sub_beads.append((bx, by, bval))
                    print(f"    No pairs found — SMAP fallback S{si}: ({bx},{by})")

        # ---- Assign each sub-bead to nearest SMAP parent ----
        for sb_x, sb_y, sb_v in sub_beads:
            # Find the nearest SMAP bead in this group
            best_si = group_indices[0]
            best_d2 = float('inf')
            for si in group_indices:
                bx, by, _ = beads[si]
                d2 = (sb_x - bx) ** 2 + (sb_y - by) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_si = si
            all_candidates.append((sb_x, sb_y, sb_v, best_si))

        # ---- Fill ring_info for each SMAP bead in this group ----
        for si in group_indices:
            bx, by, bval = beads[si]
            # Sub-beads assigned to this SMAP parent
            my_subs = [(sx, sy, sv) for sx, sy, sv in sub_beads
                       if _nearest_smap(sx, sy, beads, group_indices) == si]
            ring_info[si] = {
                'smap_bead':      (bx, by, bval),
                'roi_r1': r1, 'roi_r2': r2, 'roi_c1': c1, 'roi_c2': c2,
                'crop_raw':       crop_raw,
                'crop_smooth':    crop_smooth,
                'log_response':   neg_log,
                'lobes':          lobes_local,
                'lobe_pairs':     lobe_pairs,
                'unpaired_lobes': unpaired_lobes,
                'sub_beads':      my_subs if my_subs else [(bx, by, bval)],
                'n_found':        len(my_subs) if my_subs else 1,
                'group_indices':  group_indices,  # which SMAP beads share this ROI
            }

        if len(sub_beads) > len(group_indices):
            for si in group_indices:
                bx, by, _ = beads[si]
                my_subs = ring_info[si]['sub_beads']
                print(f"    Ring-centre S{si} ({bx},{by}) → "
                      f"{len(my_subs)} centres: "
                      + ", ".join(f"({sx},{sy})" for sx, sy, _ in my_subs))
        elif len(group_indices) > 1:
            print(f"    Merged ROI for group {group_indices}: "
                  f"{len(sub_beads)} centres from {len(lobes_local)} lobes")

    # ---- Global deduplication ----
    all_candidates.sort(key=lambda t: -t[2])
    kept_flags = [True] * len(all_candidates)
    for i in range(len(all_candidates)):
        if not kept_flags[i]:
            continue
        xi, yi = all_candidates[i][0], all_candidates[i][1]
        for j in range(i + 1, len(all_candidates)):
            if not kept_flags[j]:
                continue
            xj, yj = all_candidates[j][0], all_candidates[j][1]
            if (xi - xj) ** 2 + (yi - yj) ** 2 < dedup_distance ** 2:
                kept_flags[j] = False

    # Return (x, y, intensity, smap_idx) so caller can trace back to SMAP bead
    refined_beads = [(x, y, v, si) for (x, y, v, si), keep
                     in zip(all_candidates, kept_flags) if keep]

    # Update ring_info sub_beads / n_found to reflect dedup
    kept_set = {(x, y) for (x, y, v, _), keep
                in zip(all_candidates, kept_flags) if keep}
    for entry in ring_info:
        if entry is not None:
            entry['sub_beads'] = [(x, y, v) for (x, y, v) in entry['sub_beads']
                                  if (x, y) in kept_set]
            entry['n_found'] = len(entry['sub_beads'])

    return refined_beads, ring_info



def _nearest_smap(sx, sy, beads, group_indices):
    """Return the SMAP index in group_indices nearest to (sx, sy)."""
    best_si = group_indices[0]
    best_d2 = float('inf')
    for si in group_indices:
        bx, by, _ = beads[si]
        d2 = (sx - bx) ** 2 + (sy - by) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_si = si
    return best_si



def _crop_bead_stack_for_zfit(stack, x, y, psf_size=ZFIT_ZFIX_PSF_SIZE):
    """Crop one bead z-stack around (x=col, y=row); return None if out of bounds."""
    half = psf_size // 2
    ci, ri = int(round(x)), int(round(y))
    r1, r2 = ri - half, ri + half + 1
    c1, c2 = ci - half, ci + half + 1
    if r1 < 0 or c1 < 0 or r2 > stack.shape[1] or c2 > stack.shape[2]:
        return None
    return stack[:, r1:r2, c1:c2].astype(np.float64).copy()
