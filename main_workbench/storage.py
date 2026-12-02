"""Project-local results for single- and dual-channel TIFF inputs."""

from dataclasses import dataclass
import os
import pandas as pd
from typing import Dict, List, Optional, Union
from pathlib import Path
from .roi import (
    BEAD_MARGIN,
    CUTOFF_REL,
    ROI_DETECTION_METHOD,
    ROI_SIZE,
    Roi,
    compute_mip,
    plan_rois_for_stack,
)
import json
from dataclasses import replace
import numpy as np
import scipy.io as sio
from .modality import detect_tiff_modality, read_channel_stack


DEFAULT_PIXEL_SIZE_NM = 78.0


def find_videos(folder: Union[str, os.PathLike]) -> List[Path]:
    """Return sorted TIFF videos in ``folder`` (non-recursive)."""
    folder = Path(folder)
    vids = [
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    ]
    return sorted(vids, key=lambda p: p.name)


@dataclass
class Acquisition:
    pixel_size_nm: float = DEFAULT_PIXEL_SIZE_NM
    frame_interval_s: float = 1.0
    frame_interval_seconds: float = 1.0
    frame_interval_frames: int = 1
    z_step_nm: float = 50.0


ENSEMBLE_BEAD_IDS_KEY = "ensemble_included_bead_ids"
VIDEO_EXTENSIONS = (".tif", ".tiff")
RESULTS_DIRNAME = "results"


def _streaming_mean_std(stack):
    count = 0
    total = 0.0
    total_squared = 0.0
    for frame in stack:
        values = np.asarray(frame, dtype=np.float64)
        count += values.size
        total += float(values.sum(dtype=np.float64))
        total_squared += float(np.square(values).sum(dtype=np.float64))
    if count == 0:
        raise ValueError("Cannot normalize an empty TIFF stack")
    mean = total / count
    variance = max(0.0, total_squared / count - mean * mean)
    return (mean, max(float(np.sqrt(variance)), 1.0))


class VideoResult:
    def __init__(
        self, video_path, results_root=None, dna_channel=None, cell_channel=None
    ):
        if results_root is None:
            raise ValueError("A project-local results directory is required.")
        self._dna_channel = dna_channel
        self._cell_channel = cell_channel
        self.video_path = Path(video_path)
        self.stem = self.video_path.stem
        role_root = "{0}__dna_ch{1}__cell_ch{2}".format(
            self.stem,
            self.modality.dna_channel + 1,
            self.modality.cell_channel + 1
            if self.modality.cell_channel is not None
            else "none",
        )
        self.root = Path(results_root) / role_root
        self.data_test = self.root / "data_test"
        self.msd_dir = self.root / "msd"

    @property
    def modality(self):
        modality = detect_tiff_modality(self.video_path)
        if self._dna_channel is None:
            return modality
        count = len(modality.channel_names)
        if not 0 <= self._dna_channel < count:
            raise ValueError("DNA channel is outside the TIFF channel range.")
        if self._cell_channel is not None and (
            not 0 <= self._cell_channel < count
            or (count > 1 and self._cell_channel == self._dna_channel)
        ):
            raise ValueError(
                "Object and cell roles must identify valid channels; "
                "only single-channel videos may share the same channel."
            )
        return replace(
            modality,
            dna_channel=self._dna_channel,
            cell_channel=self._cell_channel,
            mode="dual_channel_cell_dna"
            if self._cell_channel is not None and count > 1
            else "single_channel",
        )

    @property
    def cell_motion_path(self):
        return self.root / "cell_motion.csv"

    @property
    def relative_tracks_path(self):
        return self.root / "relative_tracks.csv"

    @property
    def relative_msd_dir(self):
        return self.root / "relative_msd"

    @property
    def relative_avg_msd_path(self):
        return self.relative_msd_dir / "relative_msd_average.csv"

    def read_stack(self):
        return read_channel_stack(self.video_path, self.modality.dna_channel)

    @property
    def n_frames(self) -> int:
        modality = self.modality
        return modality.shape[modality.axes.index("T")] if "T" in modality.axes else 1

    def read_cell_stack(self):
        channel = self.modality.cell_channel
        return (
            read_channel_stack(self.video_path, channel)
            if channel is not None
            else None
        )

    def load_meta(self):
        modality = self.modality
        defaults = {
            "video": str(self.video_path),
            "stem": self.stem,
            "modality": modality.mode,
            "tiff_axes": modality.axes,
            "tiff_shape": list(modality.shape),
            "channel_names": list(modality.channel_names),
            "dna_channel_index": int(modality.dna_channel),
            "dna_channel_name": modality.dna_channel_name,
            "cell_channel_index": int(modality.cell_channel)
            if modality.cell_channel is not None
            else None,
            "cell_channel_name": modality.cell_channel_name,
        }
        if modality.pixel_size_nm is not None:
            defaults["pixel_size_nm"] = float(modality.pixel_size_nm)
        if modality.frame_interval_s is not None:
            defaults["frame_interval_s"] = float(modality.frame_interval_s)
            defaults["frame_interval_seconds"] = float(modality.frame_interval_s)
            defaults["frame_interval_frames"] = 1
        persisted = (
            json.loads(self.meta_path.read_text()) if self.meta_path.exists() else {}
        )
        defaults.update(persisted)
        return defaults

    def load_cell_motion(self):
        if not self.cell_motion_path.exists():
            return None
        import pandas as pd

        return pd.read_csv(self.cell_motion_path)

    def load_relative_tracks(self):
        if not self.relative_tracks_path.exists():
            return None
        import pandas as pd

        tracks = pd.read_csv(self.relative_tracks_path)
        for axis in ("x", "y", "z"):
            column = axis + "_rel_nm"
            if column in tracks:
                tracks[axis] = tracks[column]
        return tracks

    def prepare_data_test(
        self,
        acq: Acquisition,
        roi_size: int = ROI_SIZE,
        bead_margin: int = BEAD_MARGIN,
        roi_cutoff_rel: float = CUTOFF_REL,
        rois_override: Optional[List[Roi]] = None,
        normalization_stats: Optional[dict] = None,
    ) -> dict:
        stack = self.read_stack()
        n_frames = int(stack.shape[0])
        frame_shape = (int(stack.shape[1]), int(stack.shape[2]))
        if n_frames == 0 or min(frame_shape) < roi_size:
            raise ValueError(
                "Input must contain frames at least {0} x {0} pixels.".format(roi_size)
            )
        previous_meta = self.load_meta()
        if rois_override is None:
            rois, beads, mip = plan_rois_for_stack(
                stack, roi_size=roi_size, bead_margin=bead_margin, cutoff_rel=roi_cutoff_rel
            )
            detection_method = ROI_DETECTION_METHOD
            if not rois:
                raise ValueError(
                    "No ROI candidates passed the cutoff. Review and add ROIs first."
                )
        else:
            if not rois_override:
                raise ValueError("At least one reviewed DNA ROI is required.")
            mip = compute_mip(stack)
            beads = previous_meta.get("beads", [])
            roi_cutoff_rel = previous_meta.get("roi_cutoff_rel", roi_cutoff_rel)
            detection_method = previous_meta.get("roi_detection_method")
            clean_rois = []
            for index, roi in enumerate(rois_override):
                roi = Roi.from_dict(roi) if isinstance(roi, dict) else roi
                size = int(getattr(roi, "size", roi_size))
                x0 = int(max(0, min(int(round(roi.x0)), max(0, frame_shape[1] - size))))
                y0 = int(max(0, min(int(round(roi.y0)), max(0, frame_shape[0] - size))))
                clean_rois.append(
                    Roi(
                        index=index,
                        x0=x0,
                        y0=y0,
                        size=size,
                        bead_indices=list(getattr(roi, "bead_indices", [])),
                    )
                )
            rois = clean_rois
        use_shared = bool(
            normalization_stats
            and str(normalization_stats.get("mode")) == "shared_folder"
        )
        if use_shared:
            global_mean = float(normalization_stats["mean"])
            global_std = max(float(normalization_stats["std"]), 1.0)
            normalization_mode = "shared_folder"
        else:
            (global_mean, global_std) = _streaming_mean_std(stack)
            normalization_mode = "per_video"
        noise_dir = self.data_test / "noise"
        for directory in (noise_dir,):
            directory.mkdir(parents=True, exist_ok=True)
            for old_file in directory.glob("*.mat"):
                old_file.unlink()
        roi_index: Dict[int, dict] = {}
        file_id = 0
        for roi in rois:
            for frame_index in range(n_frames):
                file_id += 1
                raw_crop = stack[
                    frame_index, roi.y0 : roi.y0 + roi.size, roi.x0 : roi.x0 + roi.size
                ]
                crop = np.ascontiguousarray(
                    (np.asarray(raw_crop, dtype=np.float64) - global_mean) / global_std
                )
                sio.savemat(noise_dir / "im{0}.mat".format(file_id), {"g": crop})
                roi_index[file_id] = {
                    "roi_index": int(roi.index),
                    "frame": int(frame_index),
                    "x0": int(roi.x0),
                    "y0": int(roi.y0),
                    "size": int(roi.size),
                }
        self.data_test.mkdir(parents=True, exist_ok=True)
        with open(self.roi_index_path, "w") as handle:
            json.dump(
                {str(key): value for (key, value) in roi_index.items()},
                handle,
                indent=2,
            )
        self.root.mkdir(parents=True, exist_ok=True)
        np.save(self.mip_path, mip.astype(np.float32))
        modality = self.modality
        meta = {
            "video": str(self.video_path),
            "stem": self.stem,
            "n_frames": n_frames,
            "frame_shape": list(frame_shape),
            "roi_size": int(roi_size),
            "bead_margin": int(bead_margin),
            "roi_cutoff_rel": float(roi_cutoff_rel),
            "global_mean": float(global_mean),
            "global_std": float(global_std),
            "normalization_mode": normalization_mode,
            "normalization_source_folder": str(
                normalization_stats.get("target_folder", "")
            )
            if use_shared
            else str(self.video_path.parent),
            "normalization_source_n_videos": int(normalization_stats.get("n_videos", 1))
            if use_shared
            else 1,
            "pixel_size_nm": float(acq.pixel_size_nm),
            "frame_interval_s": float(acq.frame_interval_s),
            "frame_interval_seconds": float(acq.frame_interval_seconds),
            "frame_interval_frames": int(acq.frame_interval_frames),
            "z_step_nm": float(acq.z_step_nm),
            "n_rois": len(rois),
            "n_beads_detected": len(beads),
            "rois": [roi.to_dict() for roi in rois],
            "manual_rois": [roi.to_dict() for roi in rois] if rois_override else [],
            "manual_rois_used": bool(rois_override),
            "beads": [
                [float(bead[0]), float(bead[1]), float(bead[2])] for bead in beads
            ],
            "status": "prepared",
            "modality": modality.mode,
            "tiff_axes": modality.axes,
            "tiff_shape": list(modality.shape),
            "channel_names": list(modality.channel_names),
            "dna_channel_index": int(modality.dna_channel),
            "dna_channel_name": modality.dna_channel_name,
            "cell_channel_index": int(modality.cell_channel)
            if modality.cell_channel is not None
            else None,
            "cell_channel_name": modality.cell_channel_name,
        }
        for key in (
            "roi_mode",
            "roi_pair_key",
            "roi_source_video",
            "roi_source_stem",
            "msd_alpha_mode",
            "msd_fixed_alpha",
        ):
            if key in previous_meta:
                meta[key] = previous_meta[key]
        if detection_method is not None:
            meta["roi_detection_method"] = detection_method
        self.save_meta(meta)
        return meta

    @property
    def meta_path(self) -> Path:
        return self.root / "meta.json"

    @property
    def mip_path(self) -> Path:
        return self.root / "mip.npy"

    @property
    def roi_index_path(self) -> Path:
        return self.data_test / "roi_index.json"

    @property
    def raw_loc_path(self) -> Path:
        return self.root / "raw_loc.csv"

    @property
    def detections_path(self) -> Path:
        return self.root / "detections.csv"

    @property
    def tracks_path(self) -> Path:
        return self.root / "tracks.csv"

    @property
    def avg_msd_path(self) -> Path:
        return self.msd_dir / "msd_average.csv"

    def is_processed(self) -> bool:
        return self.detections_path.exists()

    def has_tracks(self) -> bool:
        return self.tracks_path.exists()

    def save_meta(self, meta: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = self.meta_path.with_suffix(".tmp")
        with open(temporary, "w") as fh:
            json.dump(meta, fh, indent=2)
        temporary.replace(self.meta_path)

    def load_ensemble_bead_ids(self, available_ids) -> set:
        """Return saved ensemble inclusions, defaulting older results to all IDs."""
        available = {int(bead_id) for bead_id in available_ids}
        meta = self.load_meta()
        if ENSEMBLE_BEAD_IDS_KEY not in meta:
            return available
        saved = meta.get(ENSEMBLE_BEAD_IDS_KEY)
        if not isinstance(saved, list):
            return available
        included = set()
        for bead_id in saved:
            try:
                included.add(int(bead_id))
            except (TypeError, ValueError):
                continue
        return included & available

    def save_ensemble_bead_ids(self, bead_ids) -> None:
        """Persist the exact track IDs included in ensemble reports."""
        meta = self.load_meta()
        meta[ENSEMBLE_BEAD_IDS_KEY] = sorted({int(bead_id) for bead_id in bead_ids})
        self.save_meta(meta)

    def stitch_detections(
        self, pixel_size_nm: Optional[float] = None, edge_guard: int = BEAD_MARGIN
    ) -> pd.DataFrame:
        """Map per-ROI ``loc.csv`` detections back to full-frame coordinates.

        Reads the ROI-local ``loc.csv`` produced by the test path (one row per
        detection: file_id-indexed via ``frame`` column), maps each detection's
        (x, y) ROI-local px to full-frame px using the ROI origin, keeps z in px
        and adds nm columns, then writes ``detections.csv``.

        Detections that fall within ``edge_guard`` px of an *interior* ROI edge
        (one that is not also the true frame border) are discarded: in dense
        fields ROIs overlap, so such a detection is a PSF-clipped *partial* of a
        bead that is cleanly detected -- well inside its home ROI -- by another
        ROI.  Dropping these edge partials keeps later clustering and tracking
        from being confused by biased duplicate points.  Detections near a true
        frame border are kept (no neighbouring ROI can localise them better).
        """
        meta = self.load_meta()
        if pixel_size_nm is None:
            pixel_size_nm = float(meta.get("pixel_size_nm", DEFAULT_PIXEL_SIZE_NM))
        fshape = meta.get("frame_shape") or [0, 0]
        (frame_h, frame_w) = (int(fshape[0]), int(fshape[1]))
        with open(self.roi_index_path, "r") as fh:
            roi_index = {int(k): v for (k, v) in json.load(fh).items()}
        loc_path = self.raw_loc_path
        if not loc_path.exists():
            raise FileNotFoundError(f"raw loc.csv missing: {loc_path}")
        df = pd.read_csv(loc_path)
        rows = []
        n_edge_dropped = 0
        for _, r in df.iterrows():
            fid = int(r["frame"])
            info = roi_index.get(fid)
            if info is None:
                continue
            (x0, y0) = (info["x0"], info["y0"])
            size = int(info.get("size", ROI_SIZE))
            lx = float(r["x"])
            ly = float(r["y"])
            near_left = lx < edge_guard and x0 > 0
            near_right = size - lx < edge_guard and x0 + size < frame_w
            near_top = ly < edge_guard and y0 > 0
            near_bottom = size - ly < edge_guard and y0 + size < frame_h
            if near_left or near_right or near_top or near_bottom:
                n_edge_dropped += 1
                continue
            x_full = lx + x0
            y_full = ly + y0
            z_px = float(r["z"])
            rows.append(
                {
                    "frame": info["frame"],
                    "roi_index": info["roi_index"],
                    "x": x_full,
                    "y": y_full,
                    "z": z_px,
                    "intensity": float(r.get("intensity", 0.0)),
                    "x_nm": x_full * pixel_size_nm,
                    "y_nm": y_full * pixel_size_nm,
                    "z_nm": z_px * pixel_size_nm,
                }
            )
        out = (
            pd.DataFrame(
                rows,
                columns=[
                    "frame",
                    "roi_index",
                    "x",
                    "y",
                    "z",
                    "intensity",
                    "x_nm",
                    "y_nm",
                    "z_nm",
                ],
            )
            .sort_values(["frame", "roi_index"])
            .reset_index(drop=True)
        )
        out.insert(0, "index", out["frame"].astype(int) + 1)
        out.to_csv(self.detections_path, index=False)
        meta["status"] = "inferred"
        meta["n_detections"] = int(len(out))
        meta["n_edge_partials_dropped"] = int(n_edge_dropped)
        self.save_meta(meta)
        return out

    def load_detections(self) -> Optional[pd.DataFrame]:
        if self.detections_path.exists():
            return pd.read_csv(self.detections_path)
        return None

    def load_tracks(self) -> Optional[pd.DataFrame]:
        if self.tracks_path.exists():
            return pd.read_csv(self.tracks_path)
        return None

    def load_mip(self) -> Optional[np.ndarray]:
        if self.mip_path.exists():
            return np.load(self.mip_path)
        return None

    def load_rois(self) -> List[Roi]:
        meta = self.load_meta()
        return [Roi.from_dict(d) for d in meta.get("rois", [])]
