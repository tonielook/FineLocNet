"""DBSCAN tracking, trajectory filling, and time-averaged MSD."""

from typing import Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN


def msd_curve(
    frames: np.ndarray, positions: np.ndarray, time_interval: float
) -> pd.DataFrame:
    """Average squared displacements at each actual frame lag."""
    steps = np.diff(frames)
    if np.any(steps <= 0):
        raise ValueError("MSD requires unique frames in increasing order.")
    if not np.isfinite(time_interval) or time_interval <= 0:
        raise ValueError("MSD requires a positive frame interval.")
    contiguous = bool(np.all(steps == 1))
    rows = []
    max_lag = int(frames[-1] - frames[0]) if len(frames) else 0
    for lag in range(1, max_lag + 1):
        if contiguous:
            displacement = positions[lag:] - positions[:-lag]
        else:
            n_origins = np.searchsorted(frames, frames[-1] - lag, side="right")
            target_frames = frames[:n_origins] + lag
            targets = np.searchsorted(frames, target_frames)
            valid = frames[targets] == target_frames
            displacement = positions[targets[valid]] - positions[:n_origins][valid]
        if len(displacement):
            time = lag * time_interval
            msd = float(np.mean(np.sum(displacement**2, axis=1)))
            rows.append((time, msd, time, lag, len(displacement)))
    return pd.DataFrame(rows, columns=["tau", "MSD", "time", "lag_frames", "n_pairs"])


def track_by_clustering(
    detections: pd.DataFrame,
    coord_cols: Tuple[str, str, str] = ("x", "y", "z"),
    eps: float = 12.0,
    min_samples: int = 5,
    z_weight: float = 0.0,
    min_age: int = 3,
) -> pd.DataFrame:
    """Track near-static beads by global spatial clustering (DBSCAN).

    Each immobilized bead forms a dense point cloud in (x, y) across frames, so
    instead of frame-by-frame association we cluster *all* detections at once.
    Each dense cluster becomes one bead with a stable id; sparse false
    positives are labelled noise and dropped.  This avoids the fragmentation
    that SORT/Kalman produces on stationary beads.

    Parameters
    ----------
    detections : DataFrame with an ``index`` column (1-based frame) and the
                 three ``coord_cols`` (plus an optional ``intensity`` column;
                 if present, the brightest detection is kept when a cluster has
                 several detections in the same frame).
    coord_cols : columns to cluster on (px ``x,y,z`` or nm ``x_nm,...``).
    eps        : DBSCAN neighbourhood radius, in the *units of coord_cols x/y*.
                 For px coords this is the bead-cloud radius in pixels.
    min_samples: minimum detections for a cluster to count as a real bead.
    z_weight   : relative weight of the z axis when clustering (0 = ignore z,
                 cluster on x/y only; useful when two beads overlap in xy but
                 sit at different z).
    min_age    : drop beads observed in fewer than this many frames.

    Returns
    -------
    DataFrame with columns ``frame, id, x, y, z`` (one row per bead per frame),
    ids are contiguous 1-based in order of descending detection count.
    """
    if detections is None or detections.empty:
        return pd.DataFrame(columns=["frame", "id", "x", "y", "z"])
    (cx, cy, cz) = coord_cols
    feats = detections[[cx, cy, cz]].to_numpy(dtype=float).copy()
    feats[:, 2] *= float(z_weight)
    labels = DBSCAN(eps=float(eps), min_samples=int(min_samples)).fit_predict(feats)
    work = detections.copy()
    work["_cluster"] = labels
    work = work[work["_cluster"] >= 0]
    if work.empty:
        return pd.DataFrame(columns=["frame", "id", "x", "y", "z"])
    has_intensity = "intensity" in work.columns
    sizes = work["_cluster"].value_counts()
    label_to_id = {lab: i + 1 for (i, lab) in enumerate(sizes.index)}
    rows = []
    for lab, g in work.groupby("_cluster"):
        if len(g) < min_age:
            continue
        bead_id = label_to_id[lab]
        for frame, fg in g.groupby("index"):
            if len(fg) > 1 and has_intensity:
                fg = fg.loc[[fg["intensity"].idxmax()]]
            else:
                fg = fg.iloc[[0]]
            r = fg.iloc[0]
            rows.append(
                {
                    "frame": int(r["index"]),
                    "id": int(bead_id),
                    "x": float(r[cx]),
                    "y": float(r[cy]),
                    "z": float(r[cz]),
                }
            )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    remap = {old: new for (new, old) in enumerate(sorted(out["id"].unique()), start=1)}
    out["id"] = out["id"].map(remap)
    return out.sort_values(["id", "frame"]).reset_index(drop=True)


def fill_track_gaps(
    tracks: pd.DataFrame, n_frames: int
) -> pd.DataFrame:
    """Fill frames 1 through n_frames, holding positions beyond observations."""
    if n_frames < 1:
        raise ValueError("Gap filling requires the video frame count.")
    if tracks.empty:
        return tracks
    full = np.arange(1, n_frames + 1)
    groups = []
    for tid, g in tracks.groupby("id"):
        g = g.sort_values("frame")
        frames = g["frame"].to_numpy(dtype=float)
        positions = g[["x", "y", "z"]].to_numpy(dtype=float)
        if (
            not np.isfinite(frames).all()
            or np.any(frames != np.rint(frames))
            or frames[0] < 1
            or frames[-1] > n_frames
            or np.any(np.diff(frames) <= 0)
        ):
            raise ValueError(
                f"Track {tid} must have unique frame numbers in 1..{n_frames}."
            )
        if not np.isfinite(positions).all():
            raise ValueError(f"Track {tid} contains nonfinite coordinates.")
        if len(g) == n_frames:
            groups.append(g)
            continue
        groups.append(
            pd.DataFrame(
                {
                    "frame": full,
                    "id": tid,
                    "x": np.interp(full, frames, positions[:, 0]),
                    "y": np.interp(full, frames, positions[:, 1]),
                    "z": np.interp(full, frames, positions[:, 2]),
                }
            )
        )
    return pd.concat(groups, ignore_index=True)


def msd_per_track(
    tracks: pd.DataFrame, time_interval: float
) -> Dict[int, pd.DataFrame]:
    """Compute per-track MSD curves. Returns ``{track_id: DataFrame}``."""
    result: Dict[int, pd.DataFrame] = {}
    if tracks is None or tracks.empty:
        return result
    for trk_id, traj in tracks.groupby("id"):
        traj = traj.sort_values("frame")
        if len(traj) < 2:
            continue
        result[int(trk_id)] = msd_curve(
            traj["frame"].to_numpy(dtype=int),
            traj[["x", "y", "z"]].to_numpy(dtype=float),
            time_interval,
        )
    return result


def average_msd(msd_dict: Dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Average MSD across tracks at each tau (mean over available tracks)."""
    if not msd_dict:
        return pd.DataFrame(columns=["time", "MSD", "n_tracks"])
    by_tau: Dict[float, list] = {}
    for df in msd_dict.values():
        for _, r in df.iterrows():
            by_tau.setdefault(float(r["time"]), []).append(float(r["MSD"]))
    times = sorted(by_tau.keys())
    return pd.DataFrame(
        {
            "time": times,
            "MSD": [float(np.mean(by_tau[t])) for t in times],
            "n_tracks": [len(by_tau[t]) for t in times],
        }
    )


def run_tracking_and_msd(
    detections,
    time_interval=1.0,
    coord_cols=("x", "y", "z"),
    *,
    n_frames: int,
    **tracker_kwargs,
):
    allowed = {"eps", "min_samples", "z_weight", "min_age"}
    unknown = set(tracker_kwargs) - allowed
    if unknown:
        raise ValueError(f"Unknown DBSCAN settings: {sorted(unknown)}")
    if tracker_kwargs.get("eps", 12.0) <= 0:
        raise ValueError("DBSCAN radius must be positive.")
    if min(tracker_kwargs.get("min_samples", 5), tracker_kwargs.get("min_age", 3)) < 1:
        raise ValueError("DBSCAN sample and track-length thresholds must be positive.")
    if tracker_kwargs.get("z_weight", 0.0) < 0:
        raise ValueError("DBSCAN Z weight cannot be negative.")
    tracks = track_by_clustering(detections, coord_cols=coord_cols, **tracker_kwargs)
    if tracks.empty:
        tracks = pd.DataFrame(columns=["frame", "id", "x", "y", "z"])
    per_track = msd_per_track(fill_track_gaps(tracks, n_frames), time_interval)
    return tracks, per_track, average_msd(per_track)
