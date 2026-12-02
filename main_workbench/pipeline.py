"""Project-local ROI, localization, DBSCAN, and optional registration operations."""

import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import _analysis
from .inference import run_inference
from .registration import (
    average_relative_msd,
    calculate_relative_tracks,
    relative_msd_per_track,
    save_relative_analysis,
    save_relative_from_existing_cell_motion,
)
from .roi import CUTOFF_REL, ROI_DETECTION_METHOD, ROI_SIZE, Roi, plan_rois_for_stack
from .tracking import fill_track_gaps
from ._registration_options import (
    get_default_registration_options as get_default_registration_options,
    get_registration_options,
    set_registration_options as set_registration_options,
)


load_msd = _analysis.load_msd


def relative_tracks_for_msd(result, absolute_tracks):
    tracks = result.load_relative_tracks()
    if tracks is None or tracks.empty or absolute_tracks is None or absolute_tracks.empty:
        return tracks
    n_frames = result.n_frames
    if len(tracks) == absolute_tracks["id"].nunique() * n_frames:
        return tracks
    prepared = fill_track_gaps(absolute_tracks, n_frames)
    motion = result.load_cell_motion()
    if motion is not None and {"cell_dx_nm", "cell_dy_nm"}.issubset(motion.columns):
        return calculate_relative_tracks(prepared, motion, allow_partial=True)

    # Older exports can contain coordinates and QC flags but no usable transforms.
    frames = prepared[["id", "frame"]].merge(
        tracks, on=["id", "frame"], how="left", validate="one_to_one", indicator=True
    )
    missing = frames.pop("_merge").eq("left_only")
    if "registration_missing" in frames:
        missing |= frames["registration_missing"].eq(True)
    frames["registration_missing"] = missing
    frames["registration_valid"] = ~missing & (
        frames["registration_valid"].eq(True) if "registration_valid" in frames else True
    )
    return frames


def load_relative_msd(result, tracks):
    if tracks is None or tracks.empty:
        return {}, pd.DataFrame()
    interval = float(result.load_meta()["frame_interval_s"])
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("Relative MSD requires a positive saved frame interval.")
    curves = relative_msd_per_track(tracks, interval)
    return curves, average_relative_msd(curves)


def _validate_acquisition(acquisition):
    if not all(
        math.isfinite(value) and value > 0
        for value in (acquisition.pixel_size_nm, acquisition.frame_interval_s)
    ):
        raise ValueError(
            "Confirm positive pixel size and frame interval before processing."
        )


def detect_rois(result, cutoff: float = CUTOFF_REL, *, stack: np.ndarray | None = None):
    if stack is None:
        stack = result.read_stack()
    if stack.ndim != 3 or stack.shape[0] == 0 or min(stack.shape[1:]) < ROI_SIZE:
        raise ValueError(f"GPP frames must be at least {ROI_SIZE} x {ROI_SIZE} pixels.")
    rois, beads, mip = plan_rois_for_stack(stack, cutoff_rel=cutoff)
    result.root.mkdir(parents=True, exist_ok=True)
    np.save(result.mip_path, mip.astype(np.float32))
    metadata = result.load_meta()
    metadata.update(
        {
            "rois": [roi.to_dict() for roi in rois],
            "manual_rois": [],
            "manual_rois_used": False,
            "beads": [list(map(float, bead)) for bead in beads],
            "n_frames": len(stack),
            "frame_shape": list(stack.shape[1:]),
            "roi_size": ROI_SIZE,
            "n_rois": len(rois),
            "n_beads_detected": len(beads),
            "roi_cutoff_rel": float(cutoff),
            "roi_detection_method": ROI_DETECTION_METHOD,
        }
    )
    result.save_meta(metadata)
    return rois


def process_video(
    result,
    cfg,
    acquisition,
    tracker_kwargs=None,
    gpu_number="0",
    register_cell=True,
    progress=print,
):
    _validate_acquisition(acquisition)
    cfg.validate()
    metadata = result.load_meta()
    rois = (
        metadata.get("manual_rois", [])
        if metadata.get("manual_rois_used")
        else metadata.get("rois")
    )
    if not rois:
        raise ValueError(
            "Detect, review, and save at least one ROI before localization."
        )
    progress(f"{result.stem}: preparing reviewed DNA ROIs.")
    result.prepare_data_test(
        acquisition,
        roi_size=cfg.H,
        rois_override=[Roi.from_dict(roi) for roi in rois],
        normalization_stats=cfg.input_normalization,
    )
    run_inference(
        result.data_test,
        cfg,
        result.raw_loc_path,
        gpu_number=gpu_number,
        progress=progress,
        log_path=result.root / "inference.log",
    )
    metadata = result.load_meta()
    metadata.update(
        {
            "checkpoint_sha256": hashlib.sha256(
                Path(cfg.checkpoint_path).read_bytes()
            ).hexdigest(),
            "checkpoint_name": Path(cfg.checkpoint_path).name,
            "model_configuration": cfg.to_dict(),
        }
    )
    result.save_meta(metadata)
    detections = result.stitch_detections(pixel_size_nm=acquisition.pixel_size_nm)
    tracks, _, _ = _analysis.save_tracks_and_msd(
        result, detections, acquisition, tracker_kwargs or {}
    )
    if register_cell and result.modality.has_cell_reference and not tracks.empty:
        reregister_video(result, acquisition, progress=progress)
    else:
        _clear_relative(result)
    progress(
        f"{result.stem}: {len(detections)} detections; "
        f"{tracks['id'].nunique()} DNA tracks."
    )
    return result


def retrack_video(
    result, acquisition, tracker_kwargs=None, register_cell=True, progress=print
):
    _validate_acquisition(acquisition)
    detections = result.load_detections()
    if detections is None:
        raise FileNotFoundError("Localize the video before rebuilding its tracks.")
    for axis in ("x", "y", "z"):
        detections[axis + "_nm"] = (
            detections[axis].astype(float) * acquisition.pixel_size_nm
        )
    detections.to_csv(result.detections_path, index=False)
    output = _analysis.save_tracks_and_msd(
        result, detections, acquisition, tracker_kwargs or {}
    )
    if register_cell and result.modality.has_cell_reference and not output[0].empty:
        reregister_video(result, acquisition, progress=progress)
    else:
        _clear_relative(result)
    metadata = result.load_meta()
    metadata["calibration_pending"] = False
    result.save_meta(metadata)
    return output


def reregister_video(result, acquisition, progress=print):
    _validate_acquisition(acquisition)
    if not result.modality.has_cell_reference:
        raise ValueError(
            "Cell-relative analysis requires a selected cell-reference channel."
        )
    tracks = result.load_tracks()
    if tracks is None or tracks.empty:
        raise ValueError("No DNA tracks are available for registration.")
    progress(f"{result.stem}: registering local cell motion.")
    return save_relative_analysis(
        result,
        tracks,
        frame_interval_s=acquisition.frame_interval_s,
        pixel_size_nm=acquisition.pixel_size_nm,
        **get_registration_options(),
    )


def save_cleaned_tracks(result, tracks, acquisition, fill_tracks=False, progress=print):
    _validate_acquisition(acquisition)
    output = _analysis.save_cleaned_tracks(
        result, tracks, acquisition, fill_tracks=fill_tracks
    )
    if output[0].empty:
        _clear_relative(result)
    elif result.modality.has_cell_reference and result.cell_motion_path.exists():
        relative, _, _ = save_relative_from_existing_cell_motion(
            result, output[0], frame_interval_s=acquisition.frame_interval_s
        )
        missing = int(relative["registration_missing"].sum())
        if missing:
            progress(
                f"{result.stem}: {missing} object-frame positions have no saved cell "
                "transform. Absolute coordinates/MSD are saved; those positions are "
                "excluded from relative MSD. Use Re-register + relative MSD to "
                "calculate their cell transforms."
            )
    return output


def _clear_relative(result):
    for path in (result.cell_motion_path, result.relative_tracks_path):
        path.unlink(missing_ok=True)
    if result.relative_msd_dir.is_dir():
        for path in result.relative_msd_dir.glob("*.csv"):
            path.unlink()
    metadata = result.load_meta()
    metadata.pop("relative_motion", None)
    result.save_meta(metadata)
