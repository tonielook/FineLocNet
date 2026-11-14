"""Essential fixed-cell lobe tracking and calibrated PSF algorithms."""
import math
from collections import defaultdict
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, gaussian_laplace
from scipy.signal import find_peaks
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from skimage.feature import peak_local_max
from sklearn.cluster import DBSCAN

PSF_AGGREGATION_LABELS = {"mean": "Mean", "median": "Median", "medoid": "Typical"}


def psf_method_label(method):
    if method == "historical median":
        return "Historical median"
    if method not in PSF_AGGREGATION_LABELS:
        raise ValueError(f"Unknown empirical PSF method: {method}")
    return PSF_AGGREGATION_LABELS[method]

def merge_projection_detections(detections_by_projection, merge_distance=6.0):
    """Merge projection detections while preserving proposal provenance.

    Each input detection is a mapping containing at least ``x``, ``y``, and
    ``score``. The strongest proposal within ``merge_distance`` is retained and
    receives a sorted ``projection_sources`` list.
    """
    proposals = []
    for projection_name, detections in detections_by_projection.items():
        for detection in detections:
            row = dict(detection)
            row["projection_source"] = str(projection_name)
            row["projection_sources"] = [str(projection_name)]
            proposals.append(row)
    proposals.sort(key=lambda row: float(row.get("score", 0.0)), reverse=True)
    merged = []
    max_dist2 = float(merge_distance) ** 2
    for proposal in proposals:
        match = None
        for kept in merged:
            dist2 = ((float(proposal["x"]) - float(kept["x"])) ** 2
                     + (float(proposal["y"]) - float(kept["y"])) ** 2)
            if dist2 <= max_dist2:
                match = kept
                break
        if match is None:
            merged.append(proposal)
        else:
            sources = set(match.get("projection_sources", []))
            sources.update(proposal.get("projection_sources", []))
            match["projection_sources"] = sorted(sources)
    return merged



def detect_persistent_lobe_centers(stack, crop_bounds=None, tile_size=176,
                                   threshold_mad=4.0, cluster_eps=5.0,
                                   minimum_frames=10,
                                   minimum_relative_score=0.35,
                                   minimum_balance=0.25,
                                   min_length=4.0, max_length=24.0,
                                   max_angle_from_vertical=20.0):
    """Detect DNA centers from temporally persistent top/bottom lobe pairs.

    Pair centers are proposed independently in every z plane and clustered in
    x/y. This bypasses projection dilution and local cell-background contrast.
    Only clusters with sufficient distinct-frame support and score relative to
    the strongest persistent cluster in that FOV are returned.
    """
    stack = np.asarray(stack, dtype=np.float64)
    if stack.ndim != 3:
        raise ValueError("stack must have shape [z, y, x]")
    if crop_bounds is None:
        row_start, row_end = 0, stack.shape[1]
        col_start, col_end = 0, stack.shape[2]
    else:
        row_start, row_end, col_start, col_end = [
            int(value) for value in crop_bounds]
    cropped = stack[:, row_start:row_end, col_start:col_end]
    pair_rows = []
    for frame_index, frame in enumerate(cropped):
        response = -gaussian_laplace(
            gaussian_filter(frame, sigma=1.0), sigma=3.0)
        peaks_all = []
        for local_row in range(0, response.shape[0], int(tile_size)):
            for local_col in range(0, response.shape[1], int(tile_size)):
                tile = response[
                    local_row:min(local_row + int(tile_size), response.shape[0]),
                    local_col:min(local_col + int(tile_size), response.shape[1])]
                median = float(np.median(tile))
                mad = 1.4826 * float(np.median(np.abs(tile - median)))
                threshold = median + float(threshold_mad) * max(mad, 1e-6)
                peaks = peak_local_max(
                    tile, min_distance=2, threshold_abs=threshold,
                    exclude_border=False)
                for peak_row, peak_col in peaks:
                    global_row = int(peak_row + local_row)
                    global_col = int(peak_col + local_col)
                    peaks_all.append((
                        global_col, global_row,
                        float(response[global_row, global_col])))
        if len(peaks_all) < 2:
            continue
        points = np.asarray([[row[0], row[1]] for row in peaks_all], dtype=float)
        values = np.asarray([row[2] for row in peaks_all], dtype=float)
        tree = cKDTree(points)
        for first, second in tree.query_pairs(float(max_length)):
            x1, y1 = points[first]
            x2, y2 = points[second]
            dx, dy = x1 - x2, y1 - y2
            length = float(np.hypot(dx, dy))
            if length < float(min_length):
                continue
            angle = float(np.degrees(np.arctan2(abs(dx), abs(dy))))
            if angle > float(max_angle_from_vertical):
                continue
            balance = min(values[first], values[second]) / max(
                values[first], values[second], 1e-12)
            if balance < float(minimum_balance):
                continue
            score = ((values[first] + values[second])
                     * (0.5 + 0.5 * balance))
            pair_rows.append({
                "frame": int(frame_index),
                "x": float((x1 + x2) / 2.0 + col_start),
                "y": float((y1 + y2) / 2.0 + row_start),
                "score": float(score),
                "length": length,
                "balance": float(balance),
                "angle_from_vertical": angle,
            })
    if not pair_rows:
        return []
    coordinates = np.asarray([[row["x"], row["y"]] for row in pair_rows])
    labels = DBSCAN(
        eps=float(cluster_eps), min_samples=int(minimum_frames)).fit_predict(
            coordinates)
    clusters = []
    for label in sorted(set(int(value) for value in labels) - {-1}):
        indices = np.flatnonzero(labels == label)
        group = [pair_rows[index] for index in indices]
        frame_count = len(set(row["frame"] for row in group))
        if frame_count < int(minimum_frames):
            continue
        clusters.append({
            "x": float(np.median([row["x"] for row in group])),
            "y": float(np.median([row["y"] for row in group])),
            "score": float(np.percentile([row["score"] for row in group], 90)),
            "frame_count": int(frame_count),
            "pair_count": int(len(group)),
            "median_length": float(np.median([
                row["length"] for row in group])),
            "median_balance": float(np.median([
                row["balance"] for row in group])),
            "frame_min": int(min(row["frame"] for row in group)),
            "frame_max": int(max(row["frame"] for row in group)),
        })
    if not clusters:
        return []
    strongest = max(row["score"] for row in clusters)
    accepted = [
        row for row in clusters
        if row["score"] >= float(minimum_relative_score) * strongest]
    accepted.sort(key=lambda row: row["score"], reverse=True)
    return accepted



def extract_lobe_pair_candidates(stack, x_pos, y_pos, crop_half=30,
                                 smooth_sigma=1.0, log_sigma=3.0,
                                 threshold_rel=0.15, min_peak_distance=2,
                                 min_length=4.0, max_length=24.0,
                                 max_angle_from_vertical=20.0,
                                 max_midpoint_offset=10.0):
    """Detect all plausible top/bottom bright-lobe pairs in every z plane."""
    stack = np.asarray(stack, dtype=np.float64)
    if stack.ndim != 3:
        raise ValueError("stack must have shape [z, y, x]")
    x_int, y_int = int(round(float(x_pos))), int(round(float(y_pos)))
    row_start = y_int - int(crop_half)
    row_end = y_int + int(crop_half) + 1
    col_start = x_int - int(crop_half)
    col_end = x_int + int(crop_half) + 1
    if (row_start < 0 or col_start < 0 or row_end > stack.shape[1]
            or col_end > stack.shape[2]):
        raise ValueError("lobe crop extends outside stack")
    expected_x = float(x_pos) - col_start
    expected_y = float(y_pos) - row_start
    frame_candidates = []
    for frame_index, frame in enumerate(stack):
        crop = frame[row_start:row_end, col_start:col_end]
        smooth = gaussian_filter(crop, sigma=float(smooth_sigma))
        response = -gaussian_laplace(smooth, sigma=float(log_sigma))
        peaks = peak_local_max(
            response, min_distance=int(min_peak_distance),
            threshold_rel=float(threshold_rel), exclude_border=2)
        candidates = []
        for first in range(len(peaks)):
            for second in range(first + 1, len(peaks)):
                y1, x1 = peaks[first]
                y2, x2 = peaks[second]
                dx, dy = float(x1 - x2), float(y1 - y2)
                length = float(np.hypot(dx, dy))
                if not float(min_length) <= length <= float(max_length):
                    continue
                angle = float(np.degrees(np.arctan2(abs(dx), abs(dy))))
                if angle > float(max_angle_from_vertical):
                    continue
                signed_angle = float(np.degrees(np.arctan2(dx, dy)))
                if signed_angle > 90.0:
                    signed_angle -= 180.0
                elif signed_angle < -90.0:
                    signed_angle += 180.0
                midpoint_x = (float(x1) + float(x2)) / 2.0
                midpoint_y = (float(y1) + float(y2)) / 2.0
                midpoint_offset = float(np.hypot(
                    midpoint_x - expected_x, midpoint_y - expected_y))
                if midpoint_offset > float(max_midpoint_offset):
                    continue
                value1 = max(float(response[y1, x1]), 0.0)
                value2 = max(float(response[y2, x2]), 0.0)
                strength = value1 + value2
                balance = min(value1, value2) / max(value1, value2, 1e-12)
                candidates.append({
                    "frame": int(frame_index),
                    "length": length,
                    "angle_from_vertical": angle,
                    "signed_angle_from_vertical": signed_angle,
                    "midpoint_x": midpoint_x,
                    "midpoint_y": midpoint_y,
                    "midpoint_offset": midpoint_offset,
                    "strength": strength,
                    "balance": float(balance),
                    "lobe1_x": float(x1),
                    "lobe1_y": float(y1),
                    "lobe2_x": float(x2),
                    "lobe2_y": float(y2),
                })
        candidates.sort(
            key=lambda row: row["strength"] * (0.5 + 0.5 * row["balance"]),
            reverse=True)
        frame_candidates.append(candidates)
    return frame_candidates



def _angle_distance(first, second):
    """Distance between unoriented line angles in degrees."""
    difference = abs(float(first) - float(second)) % 180.0
    return min(difference, 180.0 - difference)



def track_lobe_pairs(frame_candidates, max_gap=4):
    """Track one continuous physical lobe pair through z using dynamic programming."""
    states = []
    by_frame = defaultdict(list)
    for frame_index, candidates in enumerate(frame_candidates):
        if not candidates:
            continue
        maximum_strength = max(
            max(float(row.get("strength", 0.0)), 0.0) for row in candidates)
        maximum_strength = max(maximum_strength, 1e-12)
        for candidate in candidates:
            row = dict(candidate)
            row["frame"] = int(frame_index)
            strength_norm = max(float(row.get("strength", 0.0)), 0.0) / maximum_strength
            node_reward = (2.0 + 2.0 * strength_norm
                           + 1.5 * float(row.get("balance", 0.0))
                           - 0.15 * float(row.get("midpoint_offset", 0.0)))
            best_score = node_reward
            best_previous = None
            for previous_frame in range(
                    max(0, frame_index - int(max_gap)), frame_index):
                gap = frame_index - previous_frame
                for previous_index in by_frame.get(previous_frame, []):
                    previous = states[previous_index]
                    midpoint_change = float(np.hypot(
                        row["midpoint_x"] - previous["midpoint_x"],
                        row["midpoint_y"] - previous["midpoint_y"]))
                    length_change = abs(row["length"] - previous["length"])
                    angle_change = _angle_distance(
                        row["angle_from_vertical"],
                        previous["angle_from_vertical"])
                    strength_change = abs(math.log(
                        max(row["strength"], 1e-12)
                        / max(previous["strength"], 1e-12)))
                    transition_cost = (
                        0.70 * midpoint_change + 0.35 * length_change
                        + 0.03 * angle_change + 0.20 * strength_change
                        + 0.50 * max(0, gap - 1))
                    score = previous["path_score"] + node_reward - transition_cost
                    if score > best_score:
                        best_score = score
                        best_previous = previous_index
            row["path_score"] = float(best_score)
            row["previous_state"] = best_previous
            state_index = len(states)
            states.append(row)
            by_frame[frame_index].append(state_index)
    if not states:
        return []
    terminal = max(range(len(states)), key=lambda index: states[index]["path_score"])
    path = []
    while terminal is not None:
        path.append(dict(states[terminal]))
        terminal = states[terminal]["previous_state"]
    path.reverse()
    return path



def estimate_lobe_curve_center(track, n_frames, minimum_points=15,
                               mirror_half_window=20, smooth_sigma=2.0,
                               maximum_symmetry_nrmse=1.25,
                               longest_tolerance=12.0,
                               minima_tolerance=8.0):
    """Estimate focus from symmetry of a continuously tracked lobe-length curve."""
    result = {
        "passed": False,
        "status": "INSUFFICIENT_TRACK",
        "center_frame": np.nan,
        "symmetry_frame": np.nan,
        "longest_frame": np.nan,
        "minima_midpoint_frame": np.nan,
        "symmetry_nrmse": np.inf,
        "n_track_points": len(track),
        "supporting_cues": [],
        "track_frames": [],
        "track_lengths": [],
        "track_strengths": [],
        "track_balances": [],
        "track_signed_angles": [],
        "curve_frames": [],
        "smoothed_lengths": [],
        "smoothed_log_strengths": [],
        "smoothed_signed_angles": [],
        "symmetry_candidate_frames": [],
        "symmetry_scores": [],
        "symmetry_half_window": 0,
        "symmetry_smooth_sigma": float(smooth_sigma),
    }
    if len(track) < int(minimum_points):
        return result
    frames = np.array([int(row["frame"]) for row in track], dtype=int)
    lengths = np.array([float(row["length"]) for row in track], dtype=float)
    strengths = np.array([
        math.log(max(float(row.get("strength", 0.0)), 1e-12)) for row in track
    ], dtype=float)
    raw_strengths = np.array([
        max(float(row.get("strength", 0.0)), 0.0) for row in track
    ], dtype=float)
    balances = np.array([
        float(row.get("balance", np.nan)) for row in track
    ], dtype=float)
    signed_angles = np.array([
        float(row.get("signed_angle_from_vertical", np.nan))
        for row in track
    ], dtype=float)
    order = np.argsort(frames)
    frames = frames[order]
    lengths = lengths[order]
    strengths = strengths[order]
    raw_strengths = raw_strengths[order]
    balances = balances[order]
    signed_angles = signed_angles[order]
    unique_frames, unique_indices = np.unique(frames, return_index=True)
    frames = unique_frames
    lengths = lengths[unique_indices]
    strengths = strengths[unique_indices]
    raw_strengths = raw_strengths[unique_indices]
    balances = balances[unique_indices]
    signed_angles = signed_angles[unique_indices]
    if len(frames) < int(minimum_points):
        return result
    first, last = int(frames[0]), int(frames[-1])
    grid = np.arange(first, last + 1)
    smooth_length = gaussian_filter1d(
        np.interp(grid, frames, lengths), sigma=float(smooth_sigma))
    smooth_strength = gaussian_filter1d(
        np.interp(grid, frames, strengths), sigma=float(smooth_sigma))
    smooth_signed_angle = gaussian_filter1d(
        np.interp(grid, frames, signed_angles), sigma=float(smooth_sigma))
    half = int(min(
        int(mirror_half_window), max(0, (len(grid) - 1) // 2)))
    if half < 5:
        return result
    candidates = []
    for center in range(first + half, last - half + 1):
        index = center - first
        left_length = smooth_length[index-half:index]
        right_length = smooth_length[index+1:index+half+1][::-1]
        left_strength = smooth_strength[index-half:index]
        right_strength = smooth_strength[index+1:index+half+1][::-1]
        length_scale = max(float(np.std(np.r_[left_length, right_length])), 0.25)
        strength_scale = max(float(np.std(np.r_[left_strength, right_strength])), 0.05)
        length_nrmse = float(np.sqrt(np.mean(
            (left_length - right_length) ** 2)) / length_scale)
        strength_nrmse = float(np.sqrt(np.mean(
            (left_strength - right_strength) ** 2)) / strength_scale)
        score = length_nrmse + 0.25 * strength_nrmse
        candidates.append((score, length_nrmse, strength_nrmse, center))
    if not candidates:
        return result
    symmetry_score, length_nrmse, strength_nrmse, symmetry_frame = min(candidates)
    longest_frame = int(grid[np.argmax(smooth_length)])
    minima_indices, _ = find_peaks(
        -smooth_length, distance=12, prominence=0.15)
    minima = [(int(grid[index]), float(smooth_length[index]))
              for index in minima_indices]
    minima_pairs = []
    for first_index in range(len(minima)):
        for second_index in range(first_index + 1, len(minima)):
            first_frame, first_length = minima[first_index]
            second_frame, second_length = minima[second_index]
            separation = second_frame - first_frame
            if separation < 20 or separation > 90:
                continue
            difference = abs(first_length - second_length) / max(
                (first_length + second_length) / 2.0, 1e-9)
            if difference > 0.25:
                continue
            midpoint = (first_frame + second_frame) / 2.0
            pair_score = ((first_length + second_length) / 2.0
                          + 3.0 * difference - 0.01 * separation)
            minima_pairs.append((pair_score, midpoint, first_frame, second_frame))
    minima_midpoint = min(minima_pairs)[1] if minima_pairs else np.nan
    cues = [float(symmetry_frame)]
    supporting = ["curve_symmetry"]
    if abs(float(longest_frame) - float(symmetry_frame)) <= float(longest_tolerance):
        cues.append(float(longest_frame))
        supporting.append("longest_line")
    if (np.isfinite(minima_midpoint)
            and abs(float(minima_midpoint) - float(symmetry_frame))
            <= float(minima_tolerance)):
        cues.append(float(minima_midpoint))
        supporting.append("two_minima_midpoint")
    center = float(np.median(cues))
    passed = (float(symmetry_score) <= float(maximum_symmetry_nrmse)
              and len(supporting) >= 2)
    result.update({
        "passed": bool(passed),
        "status": "OK" if passed else "FOCUS_CUES_DISAGREE",
        "center_frame": center,
        "symmetry_frame": float(symmetry_frame),
        "longest_frame": float(longest_frame),
        "minima_midpoint_frame": float(minima_midpoint),
        "symmetry_nrmse": float(symmetry_score),
        "length_symmetry_nrmse": float(length_nrmse),
        "strength_symmetry_nrmse": float(strength_nrmse),
        "n_track_points": int(len(frames)),
        "track_frame_min": int(first),
        "track_frame_max": int(last),
        "supporting_cues": supporting,
        "minima": minima,
        "track_frames": frames.astype(int).tolist(),
        "track_lengths": lengths.astype(float).tolist(),
        "track_strengths": raw_strengths.astype(float).tolist(),
        "track_balances": balances.astype(float).tolist(),
        "track_signed_angles": signed_angles.astype(float).tolist(),
        "curve_frames": grid.astype(int).tolist(),
        "smoothed_lengths": smooth_length.astype(float).tolist(),
        "smoothed_log_strengths": smooth_strength.astype(float).tolist(),
        "smoothed_signed_angles": smooth_signed_angle.astype(float).tolist(),
        "symmetry_candidate_frames": [
            int(candidate[3]) for candidate in candidates],
        "symmetry_scores": [
            float(candidate[0]) for candidate in candidates],
        "symmetry_half_window": int(half),
        "symmetry_smooth_sigma": float(smooth_sigma),
    })
    return result



def align_stack_to_focus(stack, focus_index, output_frames=121):
    """Interpolate a stack onto a relative-z grid centered at ``focus_index``.

    Planes outside the acquired support are filled with NaN and excluded from
    consensus calculations.
    """
    stack = np.asarray(stack, dtype=np.float64)
    if stack.ndim != 3:
        raise ValueError("stack must have shape [z, y, x]")
    output_frames = int(output_frames)
    center = output_frames // 2
    output = np.full((output_frames,) + stack.shape[1:], np.nan, dtype=np.float64)
    valid = np.zeros(output_frames, dtype=bool)
    for output_index in range(output_frames):
        source_position = float(focus_index) + float(output_index - center)
        lower = int(math.floor(source_position))
        upper = int(math.ceil(source_position))
        if lower < 0 or upper >= stack.shape[0]:
            continue
        fraction = source_position - lower
        if upper == lower:
            output[output_index] = stack[lower]
        else:
            output[output_index] = (
                (1.0 - fraction) * stack[lower] + fraction * stack[upper])
        valid[output_index] = True
    return output, valid



def preprocess_fixed_stack(stack):
    """Local-border background subtraction and slice-sum normalization."""
    stack = np.asarray(stack, dtype=np.float64)
    output = np.full_like(stack, np.nan, dtype=np.float64)
    valid = np.isfinite(stack).all(axis=(1, 2))
    for index in np.flatnonzero(valid):
        frame = stack[index]
        border = np.concatenate([
            frame[0, :], frame[-1, :], frame[1:-1, 0], frame[1:-1, -1]])
        background = float(np.median(border))
        frame = np.clip(frame - background, 0, None)
        total = float(frame.sum())
        if total > 1e-12:
            frame /= total
        output[index] = frame
    return output, valid



def psf_correlation_matrix(blocks):
    vectors = np.asarray(blocks, dtype=float).reshape(len(blocks), -1)
    vectors = vectors - vectors.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or np.any(norms <= 1e-12):
        raise ValueError("PSF shape correlations require finite, non-flat images.")
    vectors /= norms
    correlation = np.clip(vectors @ vectors.T, -1., 1.)
    np.fill_diagonal(correlation, 1.)
    return correlation


def correlation_medoid(correlation, indices):
    if not len(indices):
        raise ValueError("A Typical PSF requires a nonempty compatible group.")
    return int(max(indices, key=lambda index: float(np.mean(correlation[index, indices]))))


def build_consensus_spline(aligned_stacks, inlier_indices, z_step_nm=50.0,
                           minimum_support=3, smooth_sigma=0.3, *,
                           half_window_frames=40, aggregation="mean", representative_index=None):
    """Combine the same complete inlier stacks throughout a fixed depth interval."""
    if aggregation not in PSF_AGGREGATION_LABELS:
        raise ValueError("PSF aggregation must be 'mean', 'median', or 'medoid' (Typical).")
    if representative_index is not None and aggregation != "medoid":
        raise ValueError("A representative index is only valid for Typical PSF construction.")
    if (not isinstance(half_window_frames, (int, np.integer))
            or half_window_frames < 1):
        raise ValueError("PSF depth half-range must be a positive integer number of frames.")
    if not np.isfinite(z_step_nm) or z_step_nm <= 0:
        raise ValueError("PSF z step must be positive and finite.")
    if not np.isfinite(smooth_sigma) or smooth_sigma < 0:
        raise ValueError("PSF smoothing sigma must be nonnegative and finite.")
    inlier_indices = [int(index) for index in inlier_indices]
    if not inlier_indices or len(inlier_indices) < int(minimum_support):
        raise ValueError("Not enough complete inliers for the empirical PSF.")
    if len(set(inlier_indices)) != len(inlier_indices):
        raise ValueError("Each PSF inlier must identify a different ROI.")
    processed = []
    shape = None
    for index in inlier_indices:
        stack, _ = preprocess_fixed_stack(aligned_stacks[index])
        center = len(stack) // 2
        lo, hi = center - half_window_frames, center + half_window_frames + 1
        if lo < 0 or hi > len(stack):
            raise ValueError("A PSF inlier does not cover the requested depth interval.")
        block = stack[lo:hi]
        if (not np.isfinite(block).all()
                or np.any(block.sum(axis=(1, 2)) <= 1e-12)):
            raise ValueError("Every PSF inlier must contain valid signal at every requested depth.")
        if shape is not None and block.shape != shape:
            raise ValueError("PSF inlier crops must have matching shapes.")
        shape = block.shape
        processed.append(block)
    if aggregation == "medoid":
        if representative_index is None:
            local = correlation_medoid(psf_correlation_matrix(processed), list(range(len(processed))))
            representative_index = inlier_indices[local]
        if representative_index not in inlier_indices:
            raise ValueError("The Typical source must belong to the supplied compatible group.")
        volume = processed[inlier_indices.index(representative_index)].copy()
    else:
        combine = np.mean if aggregation == "mean" else np.median
        volume = combine(np.stack(processed), axis=0)
    for index, frame in enumerate(volume):
        if smooth_sigma > 0:
            frame = gaussian_filter(frame, sigma=float(smooth_sigma))
        frame = np.clip(frame, 0, None)
        total = float(frame.sum())
        if total <= 1e-12:
            raise ValueError("The aggregated PSF contains an empty depth plane.")
        volume[index] = frame / total
    z_axis = np.arange(-half_window_frames, half_window_frames + 1) * float(z_step_nm)
    return {
        "psf_volume": volume.astype(np.float32),
        "z_axis_nm": z_axis.astype(np.float64),
        "z_min_nm": float(z_axis[0]),
        "z_max_nm": float(z_axis[-1]),
        "support_counts": np.full(len(z_axis), 1 if aggregation == "medoid" else len(inlier_indices), dtype=int),
        "source_range": (int(lo), int(hi)),
        "n_inliers": len(inlier_indices),
        "half_window_frames": int(half_window_frames),
        "aggregation": aggregation,
        "fixed_cohort": True,
        "n_reference_rois": 1 if aggregation == "medoid" else len(inlier_indices),
        "representative_index": int(representative_index) if aggregation == "medoid" else -1,
    }



def fit_stack_by_max_correlation(stack, psf_volume, psf_z_axis_nm,
                                 expected_z_axis_nm=None,
                                 fit_limit_nm=None,
                                 minimum_corr=0.75,
                                 maximum_median_error_nm=250.0,
                                 maximum_p90_error_nm=500.0,
                                 slope_range=(0.8, 1.2),
                                 minimum_spearman=0.90):
    """Fit each frame to the spline and validate shift, slope, and monotonicity."""
    stack_processed, stack_valid = preprocess_fixed_stack(stack)
    template = np.asarray(psf_volume, dtype=np.float64)
    z_axis = np.asarray(psf_z_axis_nm, dtype=np.float64)
    template = np.clip(template, 0, None)
    template /= template.sum(axis=(1, 2), keepdims=True).clip(min=1e-12)
    template_flat = template.reshape(len(template), -1)
    template_flat -= template_flat.mean(axis=1, keepdims=True)
    template_norm = np.linalg.norm(template_flat, axis=1).clip(min=1e-12)
    if expected_z_axis_nm is None:
        expected = ((np.arange(len(stack_processed)) - len(stack_processed) // 2)
                    * float(np.median(np.diff(z_axis))))
    else:
        expected = np.asarray(expected_z_axis_nm, dtype=np.float64)
    z_fit = np.full(len(stack_processed), np.nan, dtype=np.float64)
    corr_fit = np.full(len(stack_processed), np.nan, dtype=np.float64)
    for frame_index in np.flatnonzero(stack_valid):
        frame = stack_processed[frame_index]
        flat = frame.reshape(-1)
        flat -= flat.mean()
        norm = max(float(np.linalg.norm(flat)), 1e-12)
        correlations = (template_flat @ flat) / (template_norm * norm)
        best = int(np.argmax(correlations))
        z_fit[frame_index] = z_axis[best]
        corr_fit[frame_index] = correlations[best]
    use = stack_valid & np.isfinite(z_fit) & np.isfinite(expected)
    use &= (expected >= float(z_axis[0])) & (expected <= float(z_axis[-1]))
    if fit_limit_nm is not None and float(fit_limit_nm) > 0:
        use &= np.abs(expected) <= float(fit_limit_nm)
    expected_use = expected[use]
    fitted_use = z_fit[use]
    corr_use = corr_fit[use]
    if len(expected_use) < 3:
        return {
            "passed": False, "status": "INSUFFICIENT_Z_SUPPORT",
            "z_fit_nm": z_fit, "best_corr": corr_fit,
            "used_mask": use,
        }
    shift = float(np.median(fitted_use - expected_use))
    corrected = fitted_use - shift
    error = np.abs(corrected - expected_use)
    slope, intercept = np.polyfit(expected_use, fitted_use, 1)
    monotonicity = float(spearmanr(expected_use, fitted_use).correlation)
    if not np.isfinite(monotonicity):
        monotonicity = -1.0
    median_corr = float(np.nanmedian(corr_use))
    median_error = float(np.nanmedian(error))
    p90_error = float(np.nanpercentile(error, 90))
    maximum_error = float(np.nanmax(error))
    passed = bool(
        median_corr >= float(minimum_corr)
        and median_error <= float(maximum_median_error_nm)
        and p90_error <= float(maximum_p90_error_nm)
        and float(slope_range[0]) <= float(slope) <= float(slope_range[1])
        and monotonicity >= float(minimum_spearman))
    return {
        "passed": passed,
        "status": "OK" if passed else "ZFIT_VALIDATION_FAILED",
        "z_fit_nm": z_fit,
        "best_corr": corr_fit,
        "used_mask": use,
        "shift_nm": shift,
        "slope": float(slope),
        "intercept_nm": float(intercept),
        "spearman": monotonicity,
        "median_corr": median_corr,
        "median_abs_error_nm": median_error,
        "p90_abs_error_nm": p90_error,
        "max_abs_error_nm": maximum_error,
        "n_frames_used": int(np.sum(use)),
    }
