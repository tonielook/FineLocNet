"""Persist tracked and manually cleaned coordinate/MSD results."""

from typing import Dict, Tuple
import pandas as pd
from .storage import Acquisition, VideoResult
from .tracking import run_tracking_and_msd, msd_per_track, average_msd, fill_track_gaps


def save_tracks_and_msd(
    vr: "VideoResult", detections: pd.DataFrame, acq: Acquisition, tracker_kwargs: dict
) -> Tuple[pd.DataFrame, Dict[int, pd.DataFrame], pd.DataFrame]:
    """Run DBSCAN in nm coordinates, converting its XY radius from pixels."""
    tk = dict(tracker_kwargs or {})
    method = tk.pop("method", "cluster")
    px_nm = float(acq.pixel_size_nm)
    meta = vr.load_meta()
    if method != "cluster":
        raise ValueError("FineLocNet Workbench supports DBSCAN tracking only.")
    eps_px = float(tk.pop("eps_px", 12.0))
    params = {
        "eps": eps_px * px_nm,
        "min_samples": int(tk.get("min_samples", 5)),
        "z_weight": float(tk.get("z_weight", 0.0)),
        "min_age": int(tk.get("min_age", 3)),
    }
    (tracks, msd_dict, avg) = run_tracking_and_msd(
        detections,
        time_interval=acq.frame_interval_s,
        coord_cols=("x_nm", "y_nm", "z_nm"),
        n_frames=vr.n_frames,
        **params,
    )
    tracks.to_csv(vr.tracks_path, index=False)
    vr.msd_dir.mkdir(parents=True, exist_ok=True)
    for f in vr.msd_dir.glob("*.csv"):
        f.unlink()
    for trk_id, df in msd_dict.items():
        df.to_csv(vr.msd_dir / f"msd_track_{trk_id}.csv", index=False)
    avg.to_csv(vr.avg_msd_path, index=False)
    meta = vr.load_meta()
    meta["status"] = "tracked"
    meta["n_tracks"] = int(tracks["id"].nunique()) if not tracks.empty else 0
    meta["pixel_size_nm"] = float(acq.pixel_size_nm)
    meta["frame_interval_s"] = float(acq.frame_interval_s)
    meta["frame_interval_seconds"] = float(acq.frame_interval_seconds)
    meta["frame_interval_frames"] = int(acq.frame_interval_frames)
    meta["z_step_nm"] = float(acq.z_step_nm)
    meta["tracker"] = (
        {k: v for (k, v) in tracker_kwargs.items()}
        if tracker_kwargs
        else {"method": method}
    )
    vr.save_meta(meta)
    track_ids = tracks["id"].unique().tolist() if not tracks.empty else []
    vr.save_ensemble_bead_ids(track_ids)
    return (tracks, msd_dict, avg)


def save_cleaned_tracks(
    vr: "VideoResult",
    tracks: pd.DataFrame,
    acq: Acquisition,
    fill_tracks: bool = False,
) -> Tuple[pd.DataFrame, Dict[int, pd.DataFrame], pd.DataFrame]:
    """Persist a manually edited (cleansed) track table and recompute its MSD.

    Used after the user removes obviously-wrong detections in the table: the
    edited ``tracks`` (columns ``frame,id,x,y,z`` in nm) is written back to
    ``tracks.csv`` and per-track + average MSD CSVs are regenerated so reloading
    the video shows the cleansed result.

    MSD always uses full-video tracks. Only the explicit ``fill_tracks`` action
    also writes those positions into the editable trajectory.
    """
    tracks = tracks.sort_values(["id", "frame"]).reset_index(drop=True)
    msd_tracks = fill_track_gaps(tracks, vr.n_frames)
    if fill_tracks:
        tracks = msd_tracks
    tracks.to_csv(vr.tracks_path, index=False)
    msd_dict = msd_per_track(msd_tracks, acq.frame_interval_s)
    avg = average_msd(msd_dict)
    vr.msd_dir.mkdir(parents=True, exist_ok=True)
    for f in vr.msd_dir.glob("*.csv"):
        f.unlink()
    for trk_id, df in msd_dict.items():
        df.to_csv(vr.msd_dir / f"msd_track_{trk_id}.csv", index=False)
    avg.to_csv(vr.avg_msd_path, index=False)
    meta = vr.load_meta()
    meta["status"] = "tracked"
    meta["n_tracks"] = int(tracks["id"].nunique()) if not tracks.empty else 0
    meta["pixel_size_nm"] = float(acq.pixel_size_nm)
    meta["frame_interval_s"] = float(acq.frame_interval_s)
    meta["frame_interval_seconds"] = float(acq.frame_interval_seconds)
    meta["frame_interval_frames"] = int(acq.frame_interval_frames)
    meta["z_step_nm"] = float(acq.z_step_nm)
    meta["edited"] = True
    vr.save_meta(meta)
    available_ids = tracks["id"].unique().tolist() if not tracks.empty else []
    included_ids = vr.load_ensemble_bead_ids(available_ids)
    vr.save_ensemble_bead_ids(included_ids)
    return (tracks, msd_dict, avg)


def load_msd(
    vr: "VideoResult", tracks: pd.DataFrame
) -> Tuple[Dict[int, pd.DataFrame], pd.DataFrame]:
    """Load saved per-track and average MSD CSVs."""
    msd_dict: Dict[int, pd.DataFrame] = {}
    if vr.msd_dir.exists():
        for f in sorted(vr.msd_dir.glob("msd_track_*.csv")):
            trk_id = int(f.stem.split("_")[-1])
            msd_dict[trk_id] = pd.read_csv(f)
    if not tracks.empty and (
        set(msd_dict) != set(tracks["id"])
        or any(
            len(curve) != vr.n_frames - 1 or "lag_frames" not in curve
            for curve in msd_dict.values()
        )
    ):
        msd_dict = msd_per_track(
            fill_track_gaps(tracks, vr.n_frames), float(vr.load_meta()["frame_interval_s"])
        )
        return msd_dict, average_msd(msd_dict)
    avg = (
        pd.read_csv(vr.avg_msd_path)
        if vr.avg_msd_path.exists()
        else average_msd(msd_dict)
    )
    return (msd_dict, avg)
