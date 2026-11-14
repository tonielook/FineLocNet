"""Scientific v5 preparation; diagnostic plotting and private paths are excluded."""
import numpy as np
import pandas as pd
import tifffile
from scipy.signal import find_peaks
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from . import detection as prep
from .calibration import (merge_projection_detections, detect_persistent_lobe_centers, extract_lobe_pair_candidates, track_lobe_pairs, estimate_lobe_curve_center, align_stack_to_focus, preprocess_fixed_stack, build_consensus_spline, fit_stack_by_max_correlation)
from .images import finite, natural_key, true_value
from .calibration import PSF_AGGREGATION_LABELS, correlation_medoid, psf_correlation_matrix

STAGE1_TOP_K = 5
STAGE1_MERGE_DISTANCE = 6.0
STAGE1_PERSISTENT_MIN_FRAMES = 10
STAGE1_PERSISTENT_MIN_RELATIVE_SCORE = 0.35
STAGE1_MAX_PERSISTENT_PAIRS_PER_FRAME = 1.10
STAGE1_MIN_PERSISTENT_SUPPORT_FRAMES = 15
STAGE1_WEAK_TRACK_MAX_FRAMES = 26
STAGE1_WEAK_TRACK_MIN_BALANCE = 0.75
STAGE1_TOP_K_MIN_ROI_EDGE_MARGIN_PX = 20.0
LOBE_MIN_TRACK_POINTS = 15
LOBE_MIN_TRACK_SPAN = 30
LOBE_MIN_CONTINUITY = 0.65
LOBE_MIRROR_HALF_WINDOW = 15
LOBE_MAX_MIDPOINT_RESIDUAL_P90_PX = 2.0
LOBE_MIN_MEDIAN_BALANCE = 0.30
LOBE_MIN_SYMMETRY_CANDIDATES = 5
LOBE_BOUNDARY_MARGIN_FRAMES = 2
LOBE_REFINED_XY_HALF_WINDOW = 10
LOBE_A_SHAPE_HALF_WINDOW = 10
LOBE_A_SHAPE_INNER_HALF_WINDOW = 2
LOBE_A_SHAPE_MIN_PROMINENCE_PX = 0.25
LOBE_A_SHAPE_MAX_PEAK_OFFSET = 4
LOBE_MAX_SYMMETRY_NRMSE = 1.25
LOBE_STRENGTH_PEAK_MIN_RELATIVE = 0.75
LOBE_STRENGTH_PEAK_MIN_DISTANCE = 5
LOBE_STRENGTH_PEAK_MIN_PROMINENCE_LOG = 0.05
LOCAL_REVIEW_HALF_SIZE = 88
MAX_FOCUS_CROP_SATURATION_FRACTION = 0.01
STAGE6_LOCAL_HALF_WINDOW_FRAMES = 20
STAGE6_LOCAL_MIN_FRAMES = 31
STAGE6_LOCAL_MAX_MEDIAN_ERROR_NM = 100.0
STAGE6_LOCAL_MAX_P90_ERROR_NM = 400.0
STAGE6_LOCAL_SLOPE_RANGE = (0.73, 1.25)
STAGE6_LOCAL_MIN_SPEARMAN = 0.95
STAGE6_MIN_SYMMETRY_CANDIDATES = 5
FINAL_Z_HALF_RANGE_FRAMES = 40

def all_z_projection(stack, top_k=STAGE1_TOP_K):
    """Return an all-z top-k mean without using a nominal frame."""
    stack = np.asarray(stack)
    if stack.ndim != 3 or len(stack) == 0:
        raise ValueError("stack must have shape [z, y, x]")
    top_k = max(1, min(int(top_k), len(stack)))
    partitioned = np.partition(stack, len(stack) - top_k, axis=0)
    return partitioned[-top_k:].astype(np.float64).mean(axis=0)



def _local_bounds(shape, x_pos, y_pos, half_size):
    """Return clipped row/column bounds around one full-frame coordinate."""
    x_int, y_int = int(round(float(x_pos))), int(round(float(y_pos)))
    return (
        max(0, y_int - int(half_size)),
        min(int(shape[-2]), y_int + int(half_size)),
        max(0, x_int - int(half_size)),
        min(int(shape[-1]), x_int + int(half_size)),
    )



def compute_review_normalization(stack, x_pos, y_pos,
                                 context_half=LOCAL_REVIEW_HALF_SIZE):
    """Compute one robust transform over a bead's full-z 176x176 context."""
    stack = np.asarray(stack)
    context_bounds = _local_bounds(
        stack.shape, x_pos, y_pos, context_half)
    context = stack[
        ..., context_bounds[0]:context_bounds[1],
        context_bounds[2]:context_bounds[3]].astype(np.float64)
    if np.issubdtype(stack.dtype, np.integer):
        unsaturated = context[context < np.iinfo(stack.dtype).max]
    else:
        unsaturated = context[np.isfinite(context)]
    reference = unsaturated if unsaturated.size >= 20 else context.ravel()
    median = float(np.median(reference))
    mad = 1.4826 * float(np.median(np.abs(reference - median)))
    scale = max(mad, 1.0)
    context_z = (reference - median) / scale
    low, high = np.percentile(context_z, [1.0, 99.5])
    if high - low < 1e-6:
        low, high = float(context_z.min()), float(context_z.max())
    if high - low < 1e-6:
        high = low + 1.0
    return {
        "median": median,
        "scale": scale,
        "display_low_z": float(low),
        "display_high_z": float(high),
        "context_pixel_count": int(context.size),
        "unsaturated_pixel_count": int(unsaturated.size),
    }



def candidate_saturation_metrics(stack, x_pos, y_pos, center_frame,
                                 focus_radius=2, crop_half=30,
                                 context_half=LOCAL_REVIEW_HALF_SIZE):
    """Measure irreversible clipping near one candidate's selected center."""
    stack = np.asarray(stack)
    if not np.issubdtype(stack.dtype, np.integer):
        return {
            "focus_crop_saturation_fraction": 0.0,
            "center_context_saturation_fraction": 0.0,
            "overexposed_focus_crop": False,
        }
    center = (int(round(float(center_frame)))
              if np.isfinite(float(center_frame)) else len(stack) // 2)
    center = int(np.clip(center, 0, len(stack) - 1))
    crop_bounds = _local_bounds(stack.shape, x_pos, y_pos, crop_half)
    context_bounds = _local_bounds(stack.shape, x_pos, y_pos, context_half)
    focus_crop = stack[
        max(0, center - int(focus_radius)):
        min(len(stack), center + int(focus_radius) + 1),
        crop_bounds[0]:crop_bounds[1], crop_bounds[2]:crop_bounds[3]]
    center_context = stack[
        center, context_bounds[0]:context_bounds[1],
        context_bounds[2]:context_bounds[3]]
    dtype_max = np.iinfo(stack.dtype).max
    focus_fraction = float(np.mean(focus_crop == dtype_max))
    context_fraction = float(np.mean(center_context == dtype_max))
    return {
        "focus_crop_saturation_fraction": focus_fraction,
        "center_context_saturation_fraction": context_fraction,
        "overexposed_focus_crop": bool(
            focus_fraction > MAX_FOCUS_CROP_SATURATION_FRACTION),
    }



def _a_shape_metrics(curve_frames, curve_lengths, center_frame):
    """Measure short-long-short shape around one proposed center."""
    curve_frames = np.asarray(curve_frames, dtype=float)
    curve_lengths = np.asarray(curve_lengths, dtype=float)
    center_frame = float(center_frame)
    a_shape_center_level = np.nan
    a_shape_left_level = np.nan
    a_shape_right_level = np.nan
    a_shape_left_prominence = -np.inf
    a_shape_right_prominence = -np.inf
    a_shape_peak_offset = np.inf
    a_shape_peak_frame = np.nan
    a_shape_passed = False
    if (len(curve_frames) == len(curve_lengths) and len(curve_frames)
            and np.isfinite(center_frame)
            and np.isfinite(curve_lengths).all()):
        center_index = int(np.argmin(np.abs(curve_frames - center_frame)))
        half_window = int(LOBE_A_SHAPE_HALF_WINDOW)
        inner_half = int(LOBE_A_SHAPE_INNER_HALF_WINDOW)
        left_start = center_index - half_window
        left_end = center_index - inner_half
        right_start = center_index + inner_half + 1
        right_end = center_index + half_window + 1
        inner_start = center_index - inner_half
        inner_end = center_index + inner_half + 1
        if left_start >= 0 and right_end <= len(curve_lengths):
            inner = curve_lengths[inner_start:inner_end]
            left_shoulder = curve_lengths[left_start:left_end]
            right_shoulder = curve_lengths[right_start:right_end]
            a_shape_center_level = float(np.median(inner))
            a_shape_left_level = float(np.median(left_shoulder))
            a_shape_right_level = float(np.median(right_shoulder))
            a_shape_left_prominence = (
                a_shape_center_level - a_shape_left_level)
            a_shape_right_prominence = (
                a_shape_center_level - a_shape_right_level)
            local = curve_lengths[left_start:right_end]
            local_peak_index = left_start + int(np.argmax(local))
            a_shape_peak_offset = abs(local_peak_index - center_index)
            a_shape_peak_frame = float(curve_frames[local_peak_index])
            a_shape_passed = bool(
                a_shape_left_prominence >= LOBE_A_SHAPE_MIN_PROMINENCE_PX
                and a_shape_right_prominence >= LOBE_A_SHAPE_MIN_PROMINENCE_PX
                and a_shape_peak_offset <= LOBE_A_SHAPE_MAX_PEAK_OFFSET)
    return {
        "a_shape_passed": bool(a_shape_passed),
        "a_shape_center_level_px": float(a_shape_center_level),
        "a_shape_left_level_px": float(a_shape_left_level),
        "a_shape_right_level_px": float(a_shape_right_level),
        "a_shape_left_prominence_px": float(a_shape_left_prominence),
        "a_shape_right_prominence_px": float(a_shape_right_prominence),
        "a_shape_peak_offset_frames": float(a_shape_peak_offset),
        "a_shape_peak_frame": float(a_shape_peak_frame),
    }



def select_a_shape_symmetry_candidate(estimate):
    """Prefer A-shaped symmetry, but fall back when no A choice exists."""
    result = dict(estimate)
    candidate_frames = np.asarray(
        result.get("symmetry_candidate_frames", []), dtype=float)
    candidate_scores = np.asarray(
        result.get("symmetry_scores", []), dtype=float)
    curve_frames = np.asarray(result.get("curve_frames", []), dtype=float)
    curve_lengths = np.asarray(
        result.get("smoothed_lengths", []), dtype=float)
    result.pop("longest_frame", None)
    eligible = []
    audit_rows = []
    for candidate_frame, symmetry_score in zip(
            candidate_frames, candidate_scores):
        shape = _a_shape_metrics(
            curve_frames, curve_lengths, candidate_frame)
        if len(candidate_frames):
            boundary_distance = min(
                candidate_frame - float(candidate_frames.min()),
                float(candidate_frames.max()) - candidate_frame)
        else:
            boundary_distance = -np.inf
        is_eligible = bool(
            shape["a_shape_passed"]
            and boundary_distance >= LOBE_BOUNDARY_MARGIN_FRAMES)
        audit = {
            "frame": float(candidate_frame),
            "symmetry_score": float(symmetry_score),
            "boundary_distance": float(boundary_distance),
            "local_peak_distance": float(
                shape["a_shape_peak_offset_frames"]),
            "eligible": bool(is_eligible),
        }
        audit.update(shape)
        audit_rows.append(audit)
        if is_eligible:
            eligible.append(audit)
    result["a_shape_candidate_audit"] = audit_rows
    result["a_shape_candidate_count"] = len(eligible)
    if eligible:
        selection_pool = eligible
        a_shape_filter_applied = True
        selection_mode = "A_SHAPE_PREFERRED"
    else:
        interior = [row for row in audit_rows
                    if row["boundary_distance"] >= LOBE_BOUNDARY_MARGIN_FRAMES]
        selection_pool = interior if interior else audit_rows
        a_shape_filter_applied = False
        selection_mode = "SYMMETRY_FALLBACK_NO_A_CHOICE"
    if not selection_pool:
        result.update({
            "passed": False,
            "status": "NO_SYMMETRY_CANDIDATE",
            "center_frame": np.nan,
            "symmetry_frame": np.nan,
            "symmetry_nrmse": np.inf,
            "supporting_cues": [],
            "a_shape_filter_applied": False,
            "shape_selection_mode": "NO_SYMMETRY_CANDIDATE",
        })
        return result
    selected = min(
        selection_pool,
        key=lambda row: (
            float(row["symmetry_score"]),
            float(row["local_peak_distance"])
            if np.isfinite(float(row["local_peak_distance"])) else np.inf,
        ))
    passed = float(selected["symmetry_score"]) <= LOBE_MAX_SYMMETRY_NRMSE
    result.update({
        "passed": bool(passed),
        "status": (
            "OK" if passed else
            "A_SHAPE_SYMMETRY_SCORE_FAILED" if a_shape_filter_applied else
            "SYMMETRY_FALLBACK_SCORE_FAILED"),
        "center_frame": float(selected["frame"]),
        "symmetry_frame": float(selected["frame"]),
        "local_a_peak_frame": (
            float(selected["a_shape_peak_frame"])
            if np.isfinite(float(selected["a_shape_peak_frame"])) else
            float(selected["frame"])),
        "symmetry_nrmse": float(selected["symmetry_score"]),
        "supporting_cues": (
            ["curve_symmetry", "a_shape_preferred"]
            if a_shape_filter_applied else
            ["curve_symmetry", "shape_filter_abandoned_no_a_choice"]),
        "selected_a_shape_candidate": selected,
        "a_shape_filter_applied": bool(a_shape_filter_applied),
        "shape_selection_mode": selection_mode,
    })
    return result



def _mirror_score_at_frame(estimate, center_frame):
    """Return length/strength mirror error at one zero-based frame."""
    frames = np.asarray(estimate.get("curve_frames", []), dtype=float)
    lengths = np.asarray(estimate.get("smoothed_lengths", []), dtype=float)
    strengths = np.asarray(
        estimate.get("smoothed_log_strengths", []), dtype=float)
    center_frame = float(center_frame)
    if (not len(frames) or len(frames) != len(lengths)
            or len(frames) != len(strengths)):
        return {
            "symmetry_score": np.inf,
            "length_symmetry_nrmse": np.inf,
            "strength_symmetry_nrmse": np.inf,
            "symmetry_half_window": 0,
            "boundary_distance": -np.inf,
        }
    center_index = int(np.argmin(np.abs(frames - center_frame)))
    boundary_distance = min(center_index, len(frames) - center_index - 1)
    half = int(min(LOBE_MIRROR_HALF_WINDOW, boundary_distance))
    if half < 5:
        return {
            "symmetry_score": np.inf,
            "length_symmetry_nrmse": np.inf,
            "strength_symmetry_nrmse": np.inf,
            "symmetry_half_window": half,
            "boundary_distance": float(boundary_distance),
        }
    left_length = lengths[center_index-half:center_index]
    right_length = lengths[center_index+1:center_index+half+1][::-1]
    left_strength = strengths[center_index-half:center_index]
    right_strength = strengths[center_index+1:center_index+half+1][::-1]
    length_scale = max(
        float(np.std(np.r_[left_length, right_length])), 0.25)
    strength_scale = max(
        float(np.std(np.r_[left_strength, right_strength])), 0.05)
    length_error = float(np.sqrt(np.mean(
        (left_length - right_length) ** 2)) / length_scale)
    strength_error = float(np.sqrt(np.mean(
        (left_strength - right_strength) ** 2)) / strength_scale)
    return {
        "symmetry_score": length_error + 0.25 * strength_error,
        "length_symmetry_nrmse": length_error,
        "strength_symmetry_nrmse": strength_error,
        "symmetry_half_window": half,
        "boundary_distance": float(boundary_distance),
    }



def select_strength_peak_center(estimate):
    """Choose the strongest credible lobe peak, preferring A over V choices."""
    result = dict(estimate)
    frames = np.asarray(result.get("curve_frames", []), dtype=float)
    strengths = np.asarray(
        result.get("smoothed_log_strengths", []), dtype=float)
    lengths = np.asarray(result.get("smoothed_lengths", []), dtype=float)
    result.pop("longest_frame", None)
    if (not len(frames) or len(frames) != len(strengths)
            or len(frames) != len(lengths)):
        result.update({
            "passed": False,
            "status": "NO_STRENGTH_CURVE",
            "center_frame": np.nan,
            "symmetry_frame": np.nan,
            "symmetry_nrmse": np.inf,
            "strength_peak_candidate_audit": [],
            "shape_selection_mode": "NO_STRENGTH_CURVE",
        })
        return result

    peak_indices, _ = find_peaks(
        strengths,
        distance=LOBE_STRENGTH_PEAK_MIN_DISTANCE,
        prominence=LOBE_STRENGTH_PEAK_MIN_PROMINENCE_LOG)
    dominant_index = int(np.argmax(strengths))
    peak_indices = sorted(set(peak_indices.tolist() + [dominant_index]))
    maximum_log_strength = float(strengths[dominant_index])
    minimum_log_strength = (
        maximum_log_strength + np.log(LOBE_STRENGTH_PEAK_MIN_RELATIVE))
    audit_rows = []
    for index in peak_indices:
        frame = float(frames[index])
        shape = _a_shape_metrics(frames, lengths, frame)
        mirror = _mirror_score_at_frame(result, frame)
        row = {
            "frame": frame,
            "log_strength": float(strengths[index]),
            "relative_strength": float(np.exp(
                strengths[index] - maximum_log_strength)),
            "comparable_strength": bool(
                strengths[index] >= minimum_log_strength),
            "eligible": False,
        }
        row.update(shape)
        row.update(mirror)
        audit_rows.append(row)
    comparable = [row for row in audit_rows if row["comparable_strength"]]
    comparable_a = [row for row in comparable if row["a_shape_passed"]]
    if comparable_a:
        selection_pool = comparable_a
        a_shape_filter_applied = True
        selection_mode = "STRENGTH_PEAK_A_PREFERRED"
    else:
        selection_pool = comparable
        a_shape_filter_applied = False
        selection_mode = "STRENGTH_PEAK_NO_A_CHOICE"
    selected = max(
        selection_pool,
        key=lambda row: (
            float(row["log_strength"]),
            -float(row["symmetry_score"]),
        ))
    selected["eligible"] = True
    passed = bool(
        np.isfinite(float(selected["symmetry_score"]))
        and float(selected["symmetry_score"]) <= LOBE_MAX_SYMMETRY_NRMSE)
    result.update({
        "passed": passed,
        "status": "OK" if passed else "STRENGTH_PEAK_SYMMETRY_FAILED",
        "center_frame": float(selected["frame"]),
        "symmetry_frame": float(selected["frame"]),
        "local_a_peak_frame": (
            float(selected["a_shape_peak_frame"])
            if np.isfinite(float(selected["a_shape_peak_frame"]))
            else float(selected["frame"])),
        "symmetry_nrmse": float(selected["symmetry_score"]),
        "length_symmetry_nrmse": float(
            selected["length_symmetry_nrmse"]),
        "strength_symmetry_nrmse": float(
            selected["strength_symmetry_nrmse"]),
        "symmetry_half_window": int(selected["symmetry_half_window"]),
        "supporting_cues": (["lobe_strength_peak", "a_shape_preferred"]
                            if a_shape_filter_applied else
                            ["lobe_strength_peak", "shape_filter_abandoned_no_a_choice"]),
        "a_shape_filter_applied": a_shape_filter_applied,
        "shape_selection_mode": selection_mode,
        "a_shape_candidate_count": len(comparable_a),
        "a_shape_candidate_audit": audit_rows,
        "strength_peak_candidate_audit": audit_rows,
        "strength_peak_frame": float(selected["frame"]),
        "strength_peak_log": float(selected["log_strength"]),
        "strength_peak_relative": float(selected["relative_strength"]),
        "selected_center_boundary_distance_frames": float(
            selected["boundary_distance"]),
        "selected_a_shape_candidate": selected,
    })
    return result



def estimate_strength_peak_lobe_center(track, n_frames):
    """Estimate lobe focus from peak tracked strength with shape tie-breaking."""
    estimate = estimate_lobe_curve_center(
        track, n_frames, mirror_half_window=LOBE_MIRROR_HALF_WINDOW)
    return select_strength_peak_center(estimate)



def _track_quality_metrics(track, estimate):
    """Measure whether a lobe track constrains a physical axial center."""
    frames = np.asarray([int(row["frame"]) for row in track], dtype=int)
    balances = np.asarray([
        float(row.get("balance", np.nan)) for row in track], dtype=float)
    midpoint_x = np.asarray([
        float(row.get("midpoint_x", np.nan)) for row in track], dtype=float)
    midpoint_y = np.asarray([
        float(row.get("midpoint_y", np.nan)) for row in track], dtype=float)
    if len(frames):
        track_span = int(frames.max() - frames.min() + 1)
        continuity = float(len(np.unique(frames))) / max(track_span, 1)
    else:
        track_span = 0
        continuity = 0.0
    if (len(frames) >= 2 and np.isfinite(midpoint_x).all()
            and np.isfinite(midpoint_y).all()):
        fitted_x = np.polyval(np.polyfit(frames, midpoint_x, 1), frames)
        fitted_y = np.polyval(np.polyfit(frames, midpoint_y, 1), frames)
        midpoint_residual = np.hypot(
            midpoint_x - fitted_x, midpoint_y - fitted_y)
        midpoint_residual_p90 = float(np.percentile(midpoint_residual, 90))
    else:
        midpoint_residual_p90 = np.inf
    median_balance = (
        float(np.nanmedian(balances)) if np.isfinite(balances).any() else 0.0)
    symmetry_frames = np.asarray(
        estimate.get("symmetry_candidate_frames", []), dtype=float)
    symmetry_frame = float(estimate.get("symmetry_frame", np.nan))
    if "selected_center_boundary_distance_frames" in estimate:
        boundary_distance = float(
            estimate["selected_center_boundary_distance_frames"])
    elif len(symmetry_frames) and np.isfinite(symmetry_frame):
        boundary_distance = min(
            symmetry_frame - float(symmetry_frames.min()),
            float(symmetry_frames.max()) - symmetry_frame)
    else:
        boundary_distance = -np.inf
    shape = _a_shape_metrics(
        estimate.get("curve_frames", []),
        estimate.get("smoothed_lengths", []),
        estimate.get("center_frame", np.nan))
    return {
        "track_points": int(len(frames)),
        "track_span_frames": int(track_span),
        "track_continuity": float(continuity),
        "midpoint_residual_p90_px": float(midpoint_residual_p90),
        "median_lobe_balance": float(median_balance),
        "symmetry_candidate_count": int(len(symmetry_frames)),
        "a_shape_candidate_count": int(
            estimate.get("a_shape_candidate_count", 0)),
        "symmetry_boundary_distance_frames": float(boundary_distance),
        **shape,
    }



def qualify_lobe_track(track, estimate):
    """Return strict calibration eligibility and traceable failure reasons."""
    metrics = _track_quality_metrics(track, estimate)
    reasons = []
    if metrics["track_points"] < LOBE_MIN_TRACK_POINTS:
        reasons.append("insufficient_track_points")
    if metrics["track_span_frames"] < LOBE_MIN_TRACK_SPAN:
        reasons.append("insufficient_track_span")
    if metrics["track_continuity"] < LOBE_MIN_CONTINUITY:
        reasons.append("discontinuous_track")
    if (metrics["midpoint_residual_p90_px"]
            > LOBE_MAX_MIDPOINT_RESIDUAL_P90_PX):
        reasons.append("unstable_pair_midpoint")
    if metrics["median_lobe_balance"] < LOBE_MIN_MEDIAN_BALANCE:
        reasons.append("unbalanced_lobes")
    if metrics["symmetry_candidate_count"] < LOBE_MIN_SYMMETRY_CANDIDATES:
        reasons.append("underconstrained_symmetry")
    if (metrics["symmetry_boundary_distance_frames"]
            < LOBE_BOUNDARY_MARGIN_FRAMES):
        reasons.append("symmetry_at_search_boundary")
    if (bool(estimate.get("a_shape_filter_applied", False))
            and not metrics["a_shape_passed"]):
        reasons.append("not_a_shape")
    if not bool(estimate.get("passed", False)):
        reasons.append(str(estimate.get("status", "lobe_focus_failed")).lower())
    metrics["lobe_qualified"] = not reasons
    metrics["lobe_rejection_reasons"] = ";".join(sorted(set(reasons)))
    return metrics



def refined_xy_from_track(candidate_x, candidate_y, track, center_frame):
    """Refine full-frame x/y from robust pair midpoints near lobe focus."""
    if not track or not np.isfinite(float(center_frame)):
        return float(candidate_x), float(candidate_y)
    nearby = [row for row in track
              if abs(float(row["frame"]) - float(center_frame))
              <= LOBE_REFINED_XY_HALF_WINDOW]
    if not nearby:
        nearby = list(track)
    crop_half = 30
    col_start = int(round(float(candidate_x))) - crop_half
    row_start = int(round(float(candidate_y))) - crop_half
    refined_x = col_start + float(np.median([
        float(row["midpoint_x"]) for row in nearby]))
    refined_y = row_start + float(np.median([
        float(row["midpoint_y"]) for row in nearby]))
    return refined_x, refined_y



def analyze_lobe_candidate(stack, candidate, *, max_length=24.0, max_angle_from_vertical=20.0):
    """Track one proposal, estimate its center, and assign a Stage-3 class."""
    try:
        frame_candidates = extract_lobe_pair_candidates(
            stack, candidate["x"], candidate["y"], max_length=max_length,
            max_angle_from_vertical=max_angle_from_vertical)
        track = track_lobe_pairs(frame_candidates)
        estimate = estimate_strength_peak_lobe_center(track, len(stack))
    except ValueError as error:
        track = []
        estimate = {
            "passed": False,
            "status": str(error),
            "center_frame": np.nan,
            "symmetry_frame": np.nan,
            "local_a_peak_frame": np.nan,
            "symmetry_candidate_frames": [],
        }
    quality = qualify_lobe_track(track, estimate)
    center_frame = float(estimate.get("center_frame", np.nan))
    local_peak_frame = float(estimate.get("local_a_peak_frame", np.nan))
    initial_focus = center_frame
    saturation = candidate_saturation_metrics(
        stack, candidate["x"], candidate["y"], initial_focus)
    review_normalization = compute_review_normalization(
        stack, candidate["x"], candidate["y"])
    quality.update(saturation)
    quality.update({
        "review_norm_mode": "per_bead_176x176_full_z_robust",
        "review_norm_median": float(review_normalization["median"]),
        "review_norm_scale": float(review_normalization["scale"]),
        "review_norm_display_low_z": float(
            review_normalization["display_low_z"]),
        "review_norm_display_high_z": float(
            review_normalization["display_high_z"]),
    })
    if saturation["overexposed_focus_crop"]:
        reasons = [value for value in
                   str(quality["lobe_rejection_reasons"]).split(";") if value]
        reasons.append("overexposed_focus_crop")
        quality["lobe_qualified"] = False
        quality["lobe_rejection_reasons"] = ";".join(sorted(set(reasons)))
    refined_x, refined_y = refined_xy_from_track(
        candidate["x"], candidate["y"], track, initial_focus)
    if quality["lobe_qualified"]:
        auto_quality_status = "AUTO_QUALITY_PASS"
    elif quality["track_points"] >= LOBE_MIN_TRACK_POINTS:
        auto_quality_status = "AUTO_REVIEW_WARNING"
    else:
        auto_quality_status = "AUTO_INSUFFICIENT_TRACK"
    result = dict(candidate)
    result.update(quality)
    result.update({
        "decision": "REVIEW_CANDIDATE",
        "auto_quality_status": auto_quality_status,
        "x_stage1": float(candidate["x"]),
        "y_stage1": float(candidate["y"]),
        "x": float(refined_x),
        "y": float(refined_y),
        "initial_focus_index": float(initial_focus),
        "lobe_center_index": center_frame,
        "lobe_symmetry_index": float(estimate.get("symmetry_frame", np.nan)),
        "local_a_peak_index": local_peak_frame,
        "lobe_symmetry_nrmse": float(estimate.get("symmetry_nrmse", np.inf)),
        "lobe_status": str(estimate.get("status", "")),
        "strength_peak_frame": float(
            estimate.get("strength_peak_frame", np.nan)),
        "strength_peak_log": float(
            estimate.get("strength_peak_log", np.nan)),
        "strength_peak_relative": float(
            estimate.get("strength_peak_relative", np.nan)),
        "a_shape_filter_applied": bool(
            estimate.get("a_shape_filter_applied", False)),
        "shape_selection_mode": str(
            estimate.get("shape_selection_mode", "")),
    })
    return result, track, estimate



def _normalized_source_rows(rows, source_name):
    """Normalize incomparable proposal scores within one evidence source."""
    if not rows:
        return []
    maximum = max(float(row.get("score", 0.0)) for row in rows)
    maximum = max(maximum, 1e-12)
    output = []
    for row in rows:
        copied = dict(row)
        copied["raw_source_score"] = float(copied.get("score", 0.0))
        copied["score"] = float(copied["raw_source_score"]) / maximum
        copied["projection_source"] = str(source_name)
        output.append(copied)
    return output



def apply_stage1_proposal_gate(candidates):
    """Reject ambiguous persistent-only texture while retaining independent support."""
    output = []
    for candidate in candidates:
        row = dict(candidate)
        sources = set(str(row.get("projection_sources", "")).split(";"))
        frame_count = float(row.get("persistent_frame_count", np.nan))
        pair_count = float(row.get("persistent_pair_count", np.nan))
        pairs_per_frame = (
            pair_count / frame_count
            if np.isfinite(frame_count) and np.isfinite(pair_count)
            and frame_count > 0 else np.nan)
        persistent_only = bool(
            "persistent_lobe_pairs" in sources and "top_k_mean" not in sources)
        top_k_only = bool(
            "top_k_mean" in sources and "persistent_lobe_pairs" not in sources)
        ambiguous = bool(
            persistent_only and np.isfinite(pairs_per_frame)
            and pairs_per_frame > STAGE1_MAX_PERSISTENT_PAIRS_PER_FRAME)
        insufficient_support = bool(
            persistent_only and np.isfinite(frame_count)
            and frame_count < STAGE1_MIN_PERSISTENT_SUPPORT_FRAMES)
        weak_short_track = bool(
            persistent_only and np.isfinite(frame_count)
            and frame_count <= STAGE1_WEAK_TRACK_MAX_FRAMES
            and float(row.get("persistent_median_balance", np.nan))
            < STAGE1_WEAK_TRACK_MIN_BALANCE)
        edge_margin = float(row.get("roi_edge_margin_px", np.nan))
        edge_top_k_only = bool(
            top_k_only and np.isfinite(edge_margin)
            and edge_margin < STAGE1_TOP_K_MIN_ROI_EDGE_MARGIN_PX)
        rejection_reasons = []
        if ambiguous:
            rejection_reasons.append("ambiguous_persistent_pairs")
        if insufficient_support:
            rejection_reasons.append("insufficient_persistent_support")
        if weak_short_track:
            rejection_reasons.append("weak_short_persistent_track")
        if edge_top_k_only:
            rejection_reasons.append("top_k_only_near_roi_edge")
        passed = not rejection_reasons
        row.update({
            "persistent_pairs_per_frame": float(pairs_per_frame),
            "stage1_passed": passed,
            "stage1_status": (
                "ACCEPTED_FOR_LOBE_TRACKING" if passed else
                "REJECTED_INSUFFICIENT_SUPPORT" if insufficient_support else
                "REJECTED_WEAK_SHORT_TRACK" if weak_short_track else
                "REJECTED_TOP_K_ONLY_NEAR_ROI_EDGE" if edge_top_k_only else
                "REJECTED_AMBIGUOUS_PERSISTENT_ONLY"),
            "stage1_rejection_reason": ";".join(rejection_reasons),
        })
        output.append(row)
    return output



def detect_all_z_candidates(stack, tile_stats, base_name=None, *,
                            minimum_frames=STAGE1_PERSISTENT_MIN_FRAMES,
                            minimum_relative_score=STAGE1_PERSISTENT_MIN_RELATIVE_SCORE,
                            merge_distance=STAGE1_MERGE_DISTANCE):
    """Propose DNA from all-z top-k contrast and persistent lobe centers."""
    projection = all_z_projection(stack)
    projection -= float(projection.min())
    _, refined, _, candidate_metrics = prep.detect_and_refine_center_roi(
        projection, tile_stats)
    top_k_rows = [{
        "x": float(x_pos),
        "y": float(y_pos),
        "score": float(flux),
        "flux_roi_normalized": float(flux),
    } for x_pos, y_pos, flux, _ in refined]
    crop_bounds = prep.centered_crop_bounds(stack.shape)
    persistent_rows = detect_persistent_lobe_centers(
        stack, crop_bounds=crop_bounds,
        minimum_frames=minimum_frames,
        minimum_relative_score=minimum_relative_score)
    persistent_rows = [dict(row) for row in persistent_rows]
    merged = merge_projection_detections({
        "top_k_mean": _normalized_source_rows(top_k_rows, "top_k_mean"),
        "persistent_lobe_pairs": _normalized_source_rows(
            persistent_rows, "persistent_lobe_pairs"),
    }, merge_distance=merge_distance)
    for candidate_id, row in enumerate(merged):
        row["candidate_id"] = int(candidate_id)
        row["projection_sources"] = ";".join(row["projection_sources"])
        crop_row_start, crop_row_end, crop_col_start, crop_col_end = crop_bounds
        row["roi_edge_margin_px"] = float(min(
            float(row["x"]) - crop_col_start,
            crop_col_end - float(row["x"]),
            float(row["y"]) - crop_row_start,
            crop_row_end - float(row["y"])))
        nearest = None
        nearest_distance = np.inf
        for persistent in persistent_rows:
            distance = float(np.hypot(
                float(row["x"]) - float(persistent["x"]),
                float(row["y"]) - float(persistent["y"])))
            if distance < nearest_distance:
                nearest = persistent
                nearest_distance = distance
        if nearest is not None and nearest_distance <= merge_distance:
            for key in ("frame_count", "pair_count", "median_length",
                        "median_balance", "frame_min", "frame_max"):
                row["persistent_" + key] = nearest.get(key, np.nan)
        else:
            for key in ("frame_count", "pair_count", "median_length",
                        "median_balance", "frame_min", "frame_max"):
                row["persistent_" + key] = np.nan
    return apply_stage1_proposal_gate(merged), projection, candidate_metrics



def build_stage4_candidate_pool(fov_results):
    """Keep every Stage-3 accepted input so exclusion reasons remain auditable."""
    pooled = []
    for base_name in sorted(fov_results, key=natural_key):
        candidates = fov_results[base_name]["candidates"]
        if not candidates:
            continue
        ranked = sorted(candidates, key=lambda row: (
            int(not bool(row.get("lobe_qualified", False))),
            float(row.get("lobe_symmetry_nrmse", np.inf)),
            float(row.get("midpoint_residual_p90_px", np.inf)),
            -int(row.get("track_points", 0)),
            -float(row.get("median_lobe_balance", 0.0)),
            -float(row.get("score", 0.0)),
        ))
        for rank, candidate in enumerate(ranked, 1):
            row = dict(candidate)
            row["base_name"] = base_name
            row["stage4_fov_rank"] = int(rank)
            row["stage4_fov_candidate_count"] = len(ranked)
            pooled.append(row)
    return pooled



def select_densest_consensus_cluster(
        aligned_stacks, sources=None, central_half_window=20,
        minimum_inliers=3, correlation_minimum=.75, aggregation="mean",
        per_depth_correlation_minimum=.75):
    """Select a cluster whose pairs agree globally and at every requested depth."""
    if aggregation not in PSF_AGGREGATION_LABELS:
        raise ValueError("PSF aggregation must be 'mean', 'median', or 'medoid' (Typical).")
    for threshold in (correlation_minimum, per_depth_correlation_minimum):
        if not finite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("PSF correlation thresholds must be between zero and one.")
    if sources is None:
        sources = ["candidate_%d" % index
                   for index in range(len(aligned_stacks))]
    valid_indices = []
    processed_blocks = []
    excluded = {}
    for index, stack in enumerate(aligned_stacks):
        if stack is None:
            excluded[index] = "INPUT_INELIGIBLE"
            continue
        processed, _ = preprocess_fixed_stack(stack)
        center = len(processed) // 2
        lo = center - int(central_half_window)
        hi = center + int(central_half_window) + 1
        if lo < 0 or hi > len(processed):
            excluded[index] = "INCOMPLETE_OR_EMPTY_REFERENCE_INTERVAL"
            continue
        block = processed[lo:hi]
        if (not np.isfinite(block).all()
                or np.any(block.sum(axis=(1, 2)) <= 1e-12)):
            excluded[index] = "INCOMPLETE_OR_EMPTY_REFERENCE_INTERVAL"
            continue
        planes = block.reshape(len(block), -1)
        if np.any(np.linalg.norm(planes - planes.mean(axis=1, keepdims=True), axis=1) <= 1e-12):
            excluded[index] = "NO_DEPTH_SHAPE_CONTRAST"
            continue
        valid_indices.append(index)
        processed_blocks.append(block)
    result = {
        "passed": False,
        "status": "INSUFFICIENT_ALIGNED_CANDIDATES",
        "inlier_indices": [],
        "medoid_index": None,
        "metrics": [],
        "pairwise_correlation": np.zeros((0, 0)),
        "valid_indices": valid_indices,
        "excluded_reasons": excluded,
        "depth_correlations": np.zeros((0, 0, 0)),
    }
    if len(valid_indices) < 2:
        return result
    correlation = psf_correlation_matrix(processed_blocks)
    depth_correlations = np.stack([
        psf_correlation_matrix([block[depth] for block in processed_blocks])
        for depth in range(2 * central_half_window + 1)])
    distance = np.clip(1.0 - correlation, 0.0, 2.0)
    distance[np.isclose(correlation, 1., rtol=0, atol=1e-12)] = 0.
    distance[depth_correlations.min(axis=0) + 1e-12 < per_depth_correlation_minimum] = 2.
    np.fill_diagonal(distance, 0.0)
    hierarchy = linkage(
        squareform(distance, checks=False), method="complete")
    labels = fcluster(
        hierarchy, t=1.0 - float(correlation_minimum),
        criterion="distance")
    groups = [np.flatnonzero(labels == label)
              for label in np.unique(labels)]

    def group_score(group):
        if len(group) < 2:
            return (len(group), -np.inf, -np.inf)
        values = correlation[np.ix_(group, group)][
            np.triu_indices(len(group), 1)]
        return (len(group), float(np.median(values)), float(np.mean(values)))

    selected_local = max(groups, key=group_score)
    group_passed = len(selected_local) >= int(minimum_inliers)
    selected_set = set(int(index) for index in selected_local)
    medoid_local = correlation_medoid(correlation, selected_local)
    if aggregation == "medoid":
        consensus = processed_blocks[medoid_local]
    else:
        combine = np.mean if aggregation == "mean" else np.median
        consensus = combine(np.stack([processed_blocks[index] for index in selected_local]), axis=0)
    consensus_zero = consensus.reshape(-1) - consensus.mean()
    consensus_norm = max(float(np.linalg.norm(consensus_zero)), 1e-12)
    metrics = []
    for local_index, original_index in enumerate(valid_indices):
        block = processed_blocks[local_index]
        zero = block.reshape(-1) - block.mean()
        corr = float(np.dot(zero, consensus_zero) / max(
            np.linalg.norm(zero) * consensus_norm, 1e-12))
        rrse = float(np.sqrt(np.mean((block - consensus) ** 2)) / max(
            np.sqrt(np.mean(consensus ** 2)), 1e-12))
        peers = [int(index) for index in selected_local if index != local_index]
        profile = (depth_correlations[:, local_index, peers].min(axis=1)
                   if peers else np.full(2 * central_half_window + 1, np.nan))
        minimum_whole = float(correlation[local_index, peers].min()) if peers else np.nan
        metrics.append({
            "candidate_index": int(original_index),
            "source": str(sources[original_index]),
            "correlation_to_consensus": corr,
            "rrse_to_consensus": rrse,
            "inlier": bool(group_passed and local_index in selected_set),
            "cluster_label": int(labels[local_index]),
            "minimum_peer_correlation": minimum_whole,
            "minimum_depth_correlation": float(profile.min()),
            "middle_correlation": float(profile[central_half_window]),
            "depth_profile": profile,
        })
    inlier_indices = [int(valid_indices[index]) for index in selected_local] if group_passed else []
    selected_values = correlation[np.ix_(selected_local, selected_local)][
        np.triu_indices(len(selected_local), 1)]
    result.update({
        "passed": group_passed,
        "status": ("OK" if group_passed else "INSUFFICIENT_ALIGNED_CANDIDATES"
                   if len(valid_indices) < minimum_inliers else "NO_COHERENT_INLIER_CLUSTER"),
        "inlier_indices": inlier_indices,
        "medoid_index": int(valid_indices[medoid_local]) if group_passed else None,
        "metrics": metrics,
        "pairwise_correlation": correlation,
        "depth_correlations": depth_correlations,
        "cluster_labels": labels.astype(int).tolist(),
        "cluster_size": len(inlier_indices),
        "cluster_pairwise_min": float(np.min(selected_values)) if selected_values.size else np.nan,
        "cluster_pairwise_median": float(np.median(selected_values)) if selected_values.size else np.nan,
        "cluster_pairwise_mean": float(np.mean(selected_values)) if selected_values.size else np.nan,
        "central_half_window": int(central_half_window),
    })
    return result



def build_stage4_consensus(fov_results, output_dir, z_step_nm=50.0, *,
                           minimum_inliers=prep.CONSENSUS_MIN_INLIERS,
                           correlation_minimum=prep.CONSENSUS_CORRELATION_MIN,
                           half_window_frames=prep.CONSENSUS_HALF_WINDOW_FRAMES,
                           aggregation=prep.CONSENSUS_AGGREGATION,
                           per_depth_correlation_minimum=prep.CONSENSUS_DEPTH_CORRELATION_MIN):
    """Build and validate a fixed-cohort empirical PSF over the requested interval."""
    if aggregation not in PSF_AGGREGATION_LABELS:
        raise ValueError("PSF aggregation must be 'mean', 'median', or 'medoid' (Typical).")
    if (not isinstance(half_window_frames, (int, np.integer))
            or half_window_frames < 1):
        raise ValueError("PSF depth half-range must be a positive integer number of frames.")
    selected = build_stage4_candidate_pool(fov_results)
    aligned_stacks = []
    input_reasons = {}
    stack, last_path = None, None
    for index, row in enumerate(selected):
        reason = ""
        if not finite(row.get("initial_focus_index")):
            reason = "Initial middle frame is missing or invalid"
        elif true_value(row.get("overexposed_focus_crop", False)):
            reason = "Overexposed middle-frame crop"
        if not reason:
            if str(row["tif_path"]) != last_path:
                stack = tifffile.imread(str(row["tif_path"]))
                last_path = str(row["tif_path"])
            crop = prep._crop_bead_stack_for_zfit(
                stack, row["x"], row["y"], prep.ZFIT_ZFIX_PSF_SIZE)
            if crop is None:
                reason = "PSF crop extends outside the acquired FOV"
        if reason:
            input_reasons[index] = reason
            aligned_stacks.append(None)
            continue
        aligned, valid = align_stack_to_focus(crop, row["initial_focus_index"], output_frames=len(stack))
        row["aligned_valid_frames"] = int(valid.sum())
        aligned_stacks.append(aligned)
    sources = ["%s#%d" % (row["base_name"], int(row["candidate_id"]))
               for row in selected]
    selection = select_densest_consensus_cluster(
        aligned_stacks, sources=sources,
        central_half_window=half_window_frames,
        minimum_inliers=minimum_inliers,
        correlation_minimum=correlation_minimum, aggregation=aggregation,
        per_depth_correlation_minimum=per_depth_correlation_minimum)
    eligible = set(selection["valid_indices"])
    inlier_indices = [int(index) for index in selection["inlier_indices"]]
    reference_indices = ([int(selection["medoid_index"])] if aggregation == "medoid" and inlier_indices
                         else inlier_indices)
    provenance = {
        "aggregation": aggregation,
        "half_window_frames": int(half_window_frames),
        "half_range_nm": float(half_window_frames * z_step_nm),
        "fixed_cohort": True,
        "n_complete_candidates": len(eligible),
        "n_input_rois": len(selected),
        "n_reference_rois": len(reference_indices),
        "correlation_minimum": float(correlation_minimum),
        "per_depth_correlation_minimum": float(per_depth_correlation_minimum),
    }
    metrics = {int(row["candidate_index"]): row
               for row in selection.get("metrics", [])}
    selection_rows, depth_rows = [], []
    for index, row in enumerate(selected):
        metric = metrics.get(index, {})
        inlier = index in inlier_indices
        state = "inlier" if inlier else "outlier" if index in eligible else "ineligible"
        reason = input_reasons.get(index, selection["excluded_reasons"].get(index, ""))
        reason = {
            "INCOMPLETE_OR_EMPTY_REFERENCE_INTERVAL": "Missing or empty signal at one or more requested depths",
            "NO_DEPTH_SHAPE_CONTRAST": "A requested depth plane has no measurable shape contrast",
        }.get(reason, reason)
        if not reason:
            if inlier:
                reason = "Passes whole-stack and every-depth agreement"
            elif index in eligible:
                reason = ("Not in the selected mutually compatible group" if selection["passed"]
                          else "No sufficiently large compatible group: " + selection["status"])
            else:
                reason = "Incomplete, empty or flat data in the requested reference interval"
        selection_rows.append({
            **row,
            "source": sources[index],
            "reference_complete": int(index in eligible),
            "aggregation": aggregation,
            "half_window_frames": int(half_window_frames),
            "consensus_inlier": int(
                index in selection.get("inlier_indices", [])),
            "consensus_medoid": int(index == selection.get("medoid_index")),
            "reference_contributor": int(index in reference_indices),
            "selection_status": state,
            "selection_reason": reason,
            "compatibility_cluster": metric.get("cluster_label", np.nan),
            "correlation_to_consensus": metric.get(
                "correlation_to_consensus", np.nan),
            "rrse_to_consensus": metric.get("rrse_to_consensus", np.nan),
            "minimum_peer_correlation": metric.get("minimum_peer_correlation", np.nan),
            "minimum_depth_correlation": metric.get("minimum_depth_correlation", np.nan),
            "middle_correlation": metric.get("middle_correlation", np.nan),
            "consensus_status": (selection.get("status", "") if index in eligible
                                 else "INCOMPLETE_OR_EMPTY_REFERENCE_INTERVAL"),
        })
        for depth, value in enumerate(metric.get("depth_profile", [])):
            depth_rows.append(dict(
                base_name=row["base_name"], candidate_id=int(row["candidate_id"]),
                relative_frame=depth - half_window_frames,
                z_nm=(depth - half_window_frames) * z_step_nm,
                minimum_peer_correlation=value, consensus_inlier=int(inlier)))
    pd.DataFrame(selection_rows, columns=None if selection_rows else [
        "base_name", "candidate_id", "tif_path", "source", "consensus_inlier",
        "consensus_medoid", "correlation_to_consensus", "rrse_to_consensus",
        "consensus_status", "reference_complete", "aggregation",
        "half_window_frames", "reference_contributor", "selection_status", "selection_reason",
        "compatibility_cluster", "minimum_peer_correlation", "minimum_depth_correlation",
        "middle_correlation"]).to_csv(
        output_dir / "04_calibration_candidates.csv", index=False)
    pd.DataFrame(depth_rows, columns=(
        "base_name", "candidate_id", "relative_frame", "z_nm",
        "minimum_peer_correlation", "consensus_inlier")).to_csv(
            output_dir / "04_depth_agreement.csv", index=False)
    if not selection.get("passed", False):
        validation = {
            **provenance,
            "passed": 0,
            "status": str(selection.get("status", "CONSENSUS_FAILED")),
            "n_seed_fovs": len(fov_results),
            "n_inliers": 0,
            "heldout_pass_fraction": 0.0,
        }
        if selection["status"] == "INSUFFICIENT_ALIGNED_CANDIDATES":
            validation.update(
                status="INSUFFICIENT_COMPLETE_PSFS",
                message=(f"Only {len(eligible)} ROIs contain valid data throughout "
                         f"±{half_window_frames} frames; at least {minimum_inliers} are required. "
                         "Reduce the PSF depth half-range or review the input ROIs."))
        pd.DataFrame([validation]).to_csv(
            output_dir / "04_consensus_validation.csv", index=False)
        return {"passed": False, "selection": selection,
                "selected": selected, "validation": validation}

    local_indices = {index: local for local, index in enumerate(selection["valid_indices"])}

    def representative_for(indices):
        local = correlation_medoid(
            selection["pairwise_correlation"], [local_indices[index] for index in indices])
        return selection["valid_indices"][local]

    frame_count = len(aligned_stacks[inlier_indices[0]])
    expected_z = (np.arange(frame_count) - frame_count // 2) * z_step_nm
    heldout_rows = []
    heldout_details = []
    for heldout_index in inlier_indices:
        training = [index for index in inlier_indices
                    if index != heldout_index]
        if len(training) < 2:
            continue
        spline = build_consensus_spline(
            aligned_stacks, training, z_step_nm=z_step_nm,
            minimum_support=2, smooth_sigma=.3,
            half_window_frames=half_window_frames, aggregation=aggregation,
            representative_index=representative_for(training) if aggregation == "medoid" else None)
        fit = fit_stack_by_max_correlation(
            aligned_stacks[heldout_index], spline["psf_volume"],
            spline["z_axis_nm"], expected_z_axis_nm=expected_z,
            fit_limit_nm=(half_window_frames * z_step_nm),
            minimum_corr=prep.HELDOUT_ZFIT_MIN_CORR,
            maximum_median_error_nm=prep.HELDOUT_ZFIT_MAX_MEDIAN_ERR_NM,
            maximum_p90_error_nm=prep.HELDOUT_ZFIT_MAX_P90_ERR_NM,
            slope_range=prep.HELDOUT_ZFIT_SLOPE_RANGE,
            minimum_spearman=prep.HELDOUT_ZFIT_MIN_SPEARMAN)
        heldout_rows.append({
            "source": sources[heldout_index],
            "candidate_index": int(heldout_index),
            "reference_sources": "|".join(
                sources[index] for index in (
                    [representative_for(training)] if aggregation == "medoid" else training)),
            **{key: fit.get(key) for key in (
                "passed", "status", "shift_nm", "slope", "intercept_nm",
                "spearman", "median_corr", "median_abs_error_nm",
                "p90_abs_error_nm", "max_abs_error_nm", "n_frames_used")},
        })
        heldout_details.append({
            "source": sources[heldout_index],
            "fit": fit,
            "expected_z_nm": expected_z,
        })
    heldout = pd.DataFrame(heldout_rows)
    heldout.to_csv(output_dir / "04_heldout_zfit.csv", index=False)
    pass_fraction = (float(heldout["passed"].mean())
                     if len(heldout) else 0.0)
    global_pass = bool(
        len(heldout) >= minimum_inliers
        and pass_fraction >= prep.HELDOUT_ZFIT_MIN_PASS_FRACTION)
    final_spline = build_consensus_spline(
        aligned_stacks, inlier_indices, z_step_nm=z_step_nm,
        minimum_support=minimum_inliers, smooth_sigma=.3,
        half_window_frames=half_window_frames, aggregation=aggregation,
        representative_index=selection["medoid_index"] if aggregation == "medoid" else None)
    np.savez_compressed(
        str(output_dir / "04_consensus_psf.npz"),
        psf_volume=final_spline["psf_volume"],
        z_axis_nm=final_spline["z_axis_nm"],
        support_counts=final_spline["support_counts"],
        aggregation=aggregation, half_window_frames=half_window_frames,
        fixed_cohort=True,
        per_depth_correlation_minimum=float(per_depth_correlation_minimum),
        n_reference_rois=len(reference_indices),
        reference_sources=np.asarray([sources[index] for index in reference_indices]),
        inlier_sources=np.asarray(
            [sources[index] for index in inlier_indices]))
    validation = {
        **provenance,
        "passed": int(global_pass),
        "status": "OK" if global_pass else "HELDOUT_VALIDATION_FAILED",
        "n_seed_fovs": len(fov_results),
        "n_inliers": len(inlier_indices),
        "medoid_source": sources[int(selection["medoid_index"])],
        "minimum_middle_correlation": min(
            metric["middle_correlation"] for metric in selection["metrics"] if metric["inlier"]),
        "minimum_depth_correlation": min(
            metric["minimum_depth_correlation"] for metric in selection["metrics"] if metric["inlier"]),
        "heldout_pass_count": int(heldout["passed"].sum()),
        "heldout_total_count": len(heldout),
        "heldout_pass_fraction": pass_fraction,
        "heldout_median_corr": float(heldout["median_corr"].median()),
        "heldout_median_abs_error_nm": float(
            heldout["median_abs_error_nm"].median()),
        "heldout_median_p90_error_nm": float(
            heldout["p90_abs_error_nm"].median()),
    }
    pd.DataFrame([validation]).to_csv(
        output_dir / "04_consensus_validation.csv", index=False)
    return {
        "passed": global_pass,
        "selection": selection,
        "selected": selected,
        "spline": final_spline,
        "validation": validation,
    }



def run_stage5_zfix(fov_results, consensus, output_dir, z_step_nm=50.0, *,
                    minimum_corr=prep.HELDOUT_ZFIT_MIN_CORR):
    """Compute z-fix diagnostics for every Stage-3 review candidate."""
    fit_rows = []
    spline = consensus.get("spline")
    global_pass = bool(consensus.get("passed", False) and spline is not None)
    for base_name in sorted(fov_results, key=natural_key):
        stack = tifffile.imread(str(fov_results[base_name]["tif_path"]))
        for candidate in fov_results[base_name]["candidates"]:
            initial_focus = float(candidate["initial_focus_index"])
            crop = prep._crop_bead_stack_for_zfit(
                stack, candidate["x"], candidate["y"],
                prep.ZFIT_ZFIX_PSF_SIZE)
            if crop is None or not np.isfinite(initial_focus) or not global_pass:
                fit = {"passed": False, "status": (
                    "CROP_OR_FOCUS_INVALID" if global_pass
                    else "CONSENSUS_NOT_VALIDATED")}
                expected = np.asarray([], dtype=float)
            else:
                aligned, _ = align_stack_to_focus(
                    crop, initial_focus, output_frames=len(stack))
                expected = ((np.arange(len(aligned)) - len(aligned) // 2)
                            * z_step_nm)
                fit = fit_stack_by_max_correlation(
                    aligned, spline["psf_volume"], spline["z_axis_nm"],
                    expected_z_axis_nm=expected,
                    fit_limit_nm=(FINAL_Z_HALF_RANGE_FRAMES * z_step_nm),
                    minimum_corr=minimum_corr,
                    maximum_median_error_nm=prep.HELDOUT_ZFIT_MAX_MEDIAN_ERR_NM,
                    maximum_p90_error_nm=prep.HELDOUT_ZFIT_MAX_P90_ERR_NM,
                    slope_range=prep.HELDOUT_ZFIT_SLOPE_RANGE,
                    minimum_spearman=prep.HELDOUT_ZFIT_MIN_SPEARMAN)
            expected = np.asarray(expected, dtype=float)
            fitted_curve = np.asarray(fit.get("z_fit_nm", []), dtype=float)
            correlation_curve = np.asarray(
                fit.get("best_corr", []), dtype=float)
            used_mask = np.asarray(fit.get("used_mask", []), dtype=bool)
            local_limit_nm = (
                STAGE6_LOCAL_HALF_WINDOW_FRAMES * z_step_nm)
            local_mask = (
                used_mask & (np.abs(expected) <= local_limit_nm)
                if used_mask.size == expected.size else
                np.zeros(expected.size, dtype=bool))
            if (global_pass and fitted_curve.size == expected.size
                    and int(local_mask.sum()) >= STAGE6_LOCAL_MIN_FRAMES):
                local_expected = expected[local_mask]
                local_fitted = fitted_curve[local_mask]
                local_shift = float(np.median(
                    local_fitted - local_expected))
                local_corrected = local_fitted - local_shift
                local_residual = local_corrected - local_expected
                local_slope = float(np.polyfit(
                    local_expected, local_fitted, 1)[0])
                from scipy.stats import spearmanr
                local_spearman = float(spearmanr(
                    local_expected, local_fitted).correlation)
                if not np.isfinite(local_spearman):
                    local_spearman = -1.0
                local_corr = (
                    float(np.nanmedian(correlation_curve[local_mask]))
                    if correlation_curve.size == expected.size else np.nan)
                stage5_status = "ZFIX_COMPUTED"
            else:
                local_shift = 0.0
                local_residual = np.asarray([], dtype=float)
                local_slope = np.nan
                local_spearman = np.nan
                local_corr = np.nan
                stage5_status = (
                    "ZFIX_NOT_EVALUATED" if not global_pass else
                    "INSUFFICIENT_LOCAL_Z_SUPPORT")
            row = dict(candidate)
            row.update({
                "stage5_status": stage5_status,
                "zfit_global_validation_status": str(fit.get("status", "")),
                "zfit_global_shift_nm": float(
                    fit.get("shift_nm", 0.0) or 0.0),
                "zfix_proposed_shift_nm": float(local_shift),
                "zfit_median_corr": fit.get("median_corr", np.nan),
                "zfit_median_abs_error_nm": fit.get(
                    "median_abs_error_nm", np.nan),
                "zfit_p90_abs_error_nm": fit.get("p90_abs_error_nm", np.nan),
                "zfit_slope": fit.get("slope", np.nan),
                "zfit_spearman": fit.get("spearman", np.nan),
                "zfit_local_frame_count": int(local_mask.sum()),
                "zfit_local_median_corr": float(local_corr),
                "zfit_local_median_abs_error_nm": (
                    float(np.median(np.abs(local_residual)))
                    if local_residual.size else np.nan),
                "zfit_local_p90_abs_error_nm": (
                    float(np.percentile(np.abs(local_residual), 90))
                    if local_residual.size else np.nan),
                "zfit_local_max_abs_error_nm": (
                    float(np.max(np.abs(local_residual)))
                    if local_residual.size else np.nan),
                "zfit_local_slope": float(local_slope),
                "zfit_local_spearman": float(local_spearman),
                "expected_z_nm": expected,
                "zfit_curve_nm": np.asarray(
                    fit.get("z_fit_nm", []), dtype=float),
                "zfit_correlation_curve": np.asarray(
                    fit.get("best_corr", []), dtype=float),
                "zfit_used_mask": np.asarray(
                    fit.get("used_mask", []), dtype=bool),
                "zfit_local_mask": local_mask,
            })
            fit_rows.append(row)
    array_keys = {
        "expected_z_nm", "zfit_curve_nm", "zfit_correlation_curve",
        "zfit_used_mask", "zfit_local_mask"}
    csv_rows = [{key: value for key, value in row.items()
                 if key not in array_keys} for row in fit_rows]
    pd.DataFrame(csv_rows).to_csv(
        output_dir / "05_all_dna_zfit.csv", index=False)
    return fit_rows



def stage6_local_failure_reasons(row, *, median_error=STAGE6_LOCAL_MAX_MEDIAN_ERROR_NM,
                                p90_error=STAGE6_LOCAL_MAX_P90_ERROR_NM,
                                minimum_spearman=STAGE6_LOCAL_MIN_SPEARMAN):
    """Return local ±20-frame gates that finalize Stage-6 disposition."""
    if str(row.get("stage5_status", "")) != "ZFIX_COMPUTED":
        return str(row.get("stage5_status", ""))
    reasons = []
    if (int(row.get("symmetry_candidate_count", 0))
            < STAGE6_MIN_SYMMETRY_CANDIDATES):
        reasons.append("underconstrained_stage2_center")
    if int(row.get("zfit_local_frame_count", 0)) < STAGE6_LOCAL_MIN_FRAMES:
        reasons.append("insufficient_local_z_support")
    if (float(row.get("zfit_local_median_abs_error_nm", np.inf))
            > median_error):
        reasons.append("high_local_median_residual")
    if (float(row.get("zfit_local_p90_abs_error_nm", np.inf))
            > p90_error):
        reasons.append("high_local_p90_residual")
    slope = float(row.get("zfit_local_slope", np.nan))
    if (not np.isfinite(slope)
            or not STAGE6_LOCAL_SLOPE_RANGE[0] <= slope
            <= STAGE6_LOCAL_SLOPE_RANGE[1]):
        reasons.append("invalid_local_z_slope")
    if (float(row.get("zfit_local_spearman", -np.inf))
            < minimum_spearman):
        reasons.append("nonmonotonic_local_zfit")
    return ";".join(reasons)



def finalize_stage6_decisions(fit_rows, z_step_nm=50.0, *,
                              maximum_shift_nm=prep.ZFIT_ZFIX_MAX_SHIFT_NM,
                              median_error=STAGE6_LOCAL_MAX_MEDIAN_ERROR_NM,
                              p90_error=STAGE6_LOCAL_MAX_P90_ERROR_NM,
                              minimum_spearman=STAGE6_LOCAL_MIN_SPEARMAN):
    """Finalize GT only from local ±20-frame z-fit behavior."""
    output = []
    for original in fit_rows:
        row = dict(original)
        reasons = stage6_local_failure_reasons(
            row, median_error=median_error, p90_error=p90_error,
            minimum_spearman=minimum_spearman)
        if str(row.get("stage5_status", "")) != "ZFIX_COMPUTED":
            row.update({
                "final_decision": "PENDING_ZFIX_NOT_EVALUATED",
                "gt_eligible": 0,
                "final_focus_index": np.nan,
                "final_focus_frame": np.nan,
                "zfit_applied_shift_nm": 0.0,
            })
        elif reasons:
            row.update({
                "final_decision": "REJECTED_LOCAL_ZFIT_OUTLIER",
                "gt_eligible": 0,
                "final_focus_index": np.nan,
                "final_focus_frame": np.nan,
                "zfit_applied_shift_nm": 0.0,
            })
        else:
            shift = float(np.clip(
                row.get("zfix_proposed_shift_nm", 0.0),
                -maximum_shift_nm, maximum_shift_nm))
            final_focus = float(row["initial_focus_index"]) - shift / z_step_nm
            row.update({
                "final_decision": "GT_ACCEPTED_LOCAL_ZFIX",
                "gt_eligible": 1,
                "final_focus_index": final_focus,
                "final_focus_frame": final_focus + 1.0,
                "zfit_applied_shift_nm": shift,
            })
            minimum_index = max(
                0, int(np.ceil(final_focus - FINAL_Z_HALF_RANGE_FRAMES)))
            maximum_index = min(
                int(row.get("num_frames", 121)) - 1,
                int(np.floor(final_focus + FINAL_Z_HALF_RANGE_FRAMES)))
            row.update({
                "gt_frame_min": minimum_index + 1,
                "gt_frame_max": maximum_index + 1,
                "n_gt_frames": maximum_index - minimum_index + 1,
                "gt_z_min_nm": (
                    minimum_index - final_focus) * z_step_nm,
                "gt_z_max_nm": (
                    maximum_index - final_focus) * z_step_nm,
                "gt_z_half_range_frames": FINAL_Z_HALF_RANGE_FRAMES,
                "gt_z_half_range_nm": (FINAL_Z_HALF_RANGE_FRAMES * z_step_nm),
            })
        if not bool(row.get("gt_eligible", False)):
            row.update({
                "gt_frame_min": np.nan,
                "gt_frame_max": np.nan,
                "n_gt_frames": 0,
                "gt_z_min_nm": np.nan,
                "gt_z_max_nm": np.nan,
                "gt_z_half_range_frames": FINAL_Z_HALF_RANGE_FRAMES,
                "gt_z_half_range_nm": (FINAL_Z_HALF_RANGE_FRAMES * z_step_nm),
            })
        row["zfit_failure_reasons"] = reasons
        output.append(row)
    return output
