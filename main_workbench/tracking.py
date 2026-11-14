"""DBSCAN tracking and unchanged time-averaged MSD estimators."""

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN


def compute_msd(
    positions: np.ndarray, time_interval: float
) -> Tuple[List[float], List[float]]:
    """Compute MSD curve for one trajectory of shape (N, 3)."""
    max_tau = positions.shape[0] - 1
    (msd, tau_values) = ([], [])
    for tau in range(1, max_tau + 1):
        disp = positions[tau:] - positions[:-tau]
        msd.append(float(np.mean(np.sum(disp**2, axis=1))))
        tau_values.append(tau * time_interval)
    return (tau_values, msd)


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
    tracks: pd.DataFrame, n_frames: Optional[int] = None, extend: bool = False
) -> pd.DataFrame:
    """Fill missing frames in each track by linear interpolation.

    Beads in this assay are expected to persist for the whole acquisition, so a
    track with holes simply lost detections (missed in postprocessing or
    dropped by a filter).  For every track this fills the missing frames between
    its first and last observation by linearly interpolating x/y/z.  If
    ``extend`` is True and ``n_frames`` is given, each track is additionally
    stretched to cover *all* frames ``1..n_frames`` by holding the first/last
    observed position (constant extrapolation), so every bead lives for the full
    video.

    Returns a new tracks DataFrame with the same ``frame,id,x,y,z`` columns.
    """
    if tracks is None or tracks.empty:
        return tracks
    out_rows = []
    for tid, g in tracks.groupby("id"):
        g = g.sort_values("frame")
        frames = g["frame"].astype(int).to_numpy()
        xs = g["x"].to_numpy(dtype=float)
        ys = g["y"].to_numpy(dtype=float)
        zs = g["z"].to_numpy(dtype=float)
        if extend and n_frames:
            (lo, hi) = (1, int(n_frames))
        else:
            (lo, hi) = (int(frames.min()), int(frames.max()))
        full = np.arange(lo, hi + 1)
        xi = np.interp(full, frames, xs)
        yi = np.interp(full, frames, ys)
        zi = np.interp(full, frames, zs)
        for fr, x, y, z in zip(full, xi, yi, zi):
            out_rows.append(
                {
                    "frame": int(fr),
                    "id": int(tid),
                    "x": float(x),
                    "y": float(y),
                    "z": float(z),
                }
            )
    out = pd.DataFrame(out_rows)
    if out.empty:
        return out
    return out.sort_values(["id", "frame"]).reset_index(drop=True)


def msd_per_track(
    tracks: pd.DataFrame, time_interval: float
) -> Dict[int, pd.DataFrame]:
    """Compute per-track MSD curves. Returns ``{track_id: DataFrame}``."""
    result: Dict[int, pd.DataFrame] = {}
    if tracks is None or tracks.empty:
        return result
    for trk_id, traj in tracks.groupby("id"):
        traj = traj.sort_values("frame")
        positions = traj[["x", "y", "z"]].values
        if positions.shape[0] < 2:
            continue
        (tau_values, msd_values) = compute_msd(positions, time_interval)
        result[int(trk_id)] = pd.DataFrame(
            {"tau": tau_values, "MSD": msd_values, "time": tau_values}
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
    gap_fill=False,
    extend_full=False,
    n_frames=None,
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
    if gap_fill:
        tracks = fill_track_gaps(tracks, n_frames=n_frames, extend=extend_full)
    per_track = msd_per_track(tracks, time_interval)
    return tracks, per_track, average_msd(per_track)
