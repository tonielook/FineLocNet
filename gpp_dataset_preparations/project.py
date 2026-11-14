"""Shared dataset state with immutable review snapshots and explicit workspaces."""

import hashlib
import json
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from .images import finite, natural_key, true_value

DECISIONS = ("accept", "reject", "needs_review")
KEYS = ["base_name", "candidate_id"]
REQUIRED = KEYS + ["tif_path", "x", "y", "num_frames", "initial_focus_index"]
LEGACY_TEST_FOVS = {"F09", "F19", "F30", "F41", "F49"}


@dataclass(frozen=True)
class Calibration:
    z_step_nm: float = 50.0
    pixel_size_nm: float = 76.0
    half_range_frames: int = 40

    def __post_init__(self):
        if not finite(self.z_step_nm) or self.z_step_nm <= 0:
            raise ValueError("Axial step must be a positive, finite measurement in nm.")
        if not finite(self.pixel_size_nm) or self.pixel_size_nm <= 0:
            raise ValueError("Pixel size must be a positive, finite measurement in nm.")
        if self.half_range_frames != 40:
            raise ValueError("Dataset preparation uses a fixed ±40-frame GT range.")


def new_directory(path):
    """Fail even for an empty existing folder; never reset a user directory."""
    path = Path(path).expanduser().absolute()
    path.mkdir(parents=True, exist_ok=False)
    return path


def source_tiffs(folder):
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise FileNotFoundError(f"TIFF folder not found: {folder}")
    paths = sorted((p for p in folder.iterdir()
                    if p.is_file() and p.suffix.lower() in (".tif", ".tiff")),
                   key=lambda p: natural_key(p.name))
    if not paths:
        raise ValueError("No TIFF files found directly inside the selected folder.")
    return paths


def source_path(path):
    """Resolve the selected folder without dereferencing a TIFF symlink."""
    path = Path(path).expanduser()
    return path.parent.resolve() / path.name


def workspace_destination(parent, source):
    parent = Path(parent).expanduser().resolve()
    if not parent.is_dir():
        raise FileNotFoundError(f"Workspace parent folder not found: {parent}")
    return parent / f"{datetime.now():%Y%m%d_%H%M%S_%f}_preps_{Path(source).name}"


def validate_rows(rows, tiff_root=None):
    rows = rows.copy()
    missing = [name for name in REQUIRED if name not in rows]
    if missing:
        raise ValueError("Candidate table is missing: " + ", ".join(missing))
    if rows.empty:
        raise ValueError("No candidates were found. Review the preceding stage or choose other source TIFFs.")
    rows["base_name"] = rows["base_name"].astype(str)
    ids = pd.to_numeric(rows["candidate_id"], errors="raise")
    if not np.isfinite(ids).all() or (ids != np.floor(ids)).any():
        raise ValueError("Candidate IDs must be finite integers.")
    rows["candidate_id"] = ids.astype(int)
    if rows.duplicated(KEYS).any():
        raise ValueError("Candidate keys (field name, candidate ID) must be unique.")
    geometry = {}
    relocated = {}
    root = Path(tiff_root).expanduser().resolve() if tiff_root else None
    for original in rows["tif_path"].astype(str).unique():
        path = Path(original).expanduser()
        if root:
            matches = [p for p in root.rglob(path.name) if p.is_file()]
            if len(matches) != 1:
                raise ValueError(f"Relocation needs exactly one TIFF named {path.name}; found {len(matches)}.")
            path = matches[0]
        if not path.is_file():
            raise FileNotFoundError(f"Source TIFF not found: {path}. Use the TIFF relocation folder.")
        path = path.resolve()
        with tifffile.TiffFile(path) as handle:
            shape = handle.pages[0].shape
            if len(shape) != 2 or any(page.shape != shape for page in handle.pages):
                raise ValueError(f"{path.name}: expected equal-sized, grayscale z pages.")
            geometry[str(path)] = (shape[1], shape[0], len(handle.pages))
        relocated[original] = str(path)
    rows["tif_path"] = rows["tif_path"].astype(str).map(relocated)
    rows["frame_width"] = rows["tif_path"].map(lambda p: geometry[p][0])
    rows["frame_height"] = rows["tif_path"].map(lambda p: geometry[p][1])
    actual_counts = rows["tif_path"].map(lambda p: geometry[p][2])
    counts = pd.to_numeric(rows["num_frames"], errors="raise")
    if not (counts == actual_counts).all():
        raise ValueError("Candidate frame counts differ from source TIFF page counts.")
    rows["num_frames"] = actual_counts
    for name, extent in (("x", "frame_width"), ("y", "frame_height")):
        rows[name] = pd.to_numeric(rows[name], errors="raise")
        if not (np.isfinite(rows[name]) & (rows[name] >= 0) &
                (rows[name] < rows[extent])).all():
            raise ValueError(f"Candidate {name} coordinates must be inside each source image.")
    for fov, subset in rows.groupby("base_name"):
        if subset["tif_path"].nunique() != 1:
            raise ValueError(f"Field {fov} refers to multiple TIFFs.")
    return rows.sort_values(KEYS).reset_index(drop=True)


def spatial_columns(rows):
    rows = rows.copy()
    rows["field_x"] = 2 * rows["x"] / np.maximum(rows["frame_width"] - 1, 1) - 1
    rows["field_y"] = 2 * rows["y"] / np.maximum(rows["frame_height"] - 1, 1) - 1
    rows["radius_percent"] = 100 * np.hypot(rows["field_x"], rows["field_y"]) / np.sqrt(2)
    rows["focus_crop_saturation_percent"] = 100 * pd.to_numeric(
        rows.get("focus_crop_saturation_fraction", pd.Series(np.nan, index=rows.index)),
        errors="coerce")
    return rows


def filter_candidates(rows, decisions=DECISIONS, sources=("human", "automatic"),
                      fov="all", radius_min=0, radius_max=100,
                      saturation_max=100, search="", auto_quality="all",
                      lobe_mode="all", zfit_mode="all"):
    mask = rows["effective_decision"].isin(decisions) & rows["decision_source"].isin(sources)
    if fov != "all":
        mask &= rows["base_name"] == fov
    mask &= rows["radius_percent"].between(radius_min, radius_max)
    mask &= rows["focus_crop_saturation_percent"].fillna(0) <= saturation_max
    if search:
        identity = rows["base_name"] + rows["candidate_id"].map(lambda v: f" B{v:02d}")
        mask &= identity.str.contains(search, case=False, regex=False)
    if auto_quality != "all":
        mask &= rows.get("auto_quality_status", pd.Series("", index=rows.index)) == auto_quality
    if lobe_mode != "all":
        qualified = rows.get("lobe_qualified", pd.Series(False, index=rows.index)).map(true_value)
        mask &= qualified if lobe_mode == "qualified" else ~qualified
    if zfit_mode != "all":
        evaluated = rows["has_final_review"].map(true_value)
        flagged = rows.get("zfit_failure_reasons", pd.Series("", index=rows.index)).fillna("").str.strip().ne("")
        mask &= (evaluated & ~flagged if zfit_mode == "clean" else
                 evaluated & flagged if zfit_mode == "flagged" else ~evaluated)
    return rows.loc[mask].copy().reset_index(drop=True)


class DatasetProject:
    """Reads imports without side effects; all modifications belong to a new workspace."""

    def __init__(self, root, manifest):
        self.root = Path(root).resolve()
        self.manifest = manifest
        self.calibration = Calibration(**manifest["calibration"])
        self.stage3 = self._read("stage3")
        self.final = self._read("final")

    def _read(self, name):
        filename = self.manifest.get(name)
        if not filename:
            return pd.DataFrame()
        path = (self.root / filename).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Workspace table must be inside the workspace.")
        return pd.read_csv(path)

    @classmethod
    def open(cls, root):
        root = Path(root)
        manifest = json.loads((root / "project.json").read_text())
        if manifest.get("schema") != 1:
            raise ValueError("Unsupported GPP Dataset Preparations workspace.")
        project = cls(root, manifest)
        if project.stage3.empty:
            if not manifest.get("draft"):
                raise ValueError("Workspace has no candidate table.")
            if not project.source_paths:
                raise ValueError("The data workspace has no source TIFFs.")
            for path in project.source_paths:
                if not path.is_file():
                    raise FileNotFoundError(f"Source TIFF not found: {path}")
        else:
            project.stage3 = validate_rows(project.stage3)
        if not project.final.empty:
            project.final = validate_rows(project.final)
        return project

    @property
    def source_paths(self):
        values = self.manifest.get("source_files")
        if values is None:
            values = self.stage3["tif_path"].unique() if not self.stage3.empty else []
        paths = [source_path(value) for value in values]
        targets = self.manifest.get("source_targets", {})
        for value, path in zip(values, paths):
            expected = targets.get(str(value))
            if expected is not None and path.resolve() != Path(expected):
                raise ValueError(f"Source TIFF link target changed: {path}. Restore the link or create a new workspace.")
        return paths

    @property
    def source_folder(self):
        parents = {path.parent for path in self.source_paths}
        value = self.manifest.get("source_folder")
        if value is not None:
            folder = Path(value).expanduser().resolve()
            if parents != {folder}:
                raise ValueError("Workspace TIFF references do not belong to its source folder.")
            return folder
        return next(iter(parents)) if len(parents) == 1 else None

    @classmethod
    def create_workspace(cls, source, root, calibration=None, paths=None):
        source = Path(source).expanduser().resolve()
        paths = source_tiffs(source) if paths is None else [source_path(p) for p in paths]
        if not paths or any(p.parent != source or not p.is_file() for p in paths):
            raise ValueError("A data workspace must reference TIFFs from one source folder.")
        if len({path.resolve() for path in paths}) != len(paths):
            raise ValueError("Source TIFFs must be distinct; multiple links to the same file are not allowed.")
        root = new_directory(root)
        manifest = {"schema": 1, "draft": True, "source_folder": str(source),
                    "source_files": [str(p) for p in paths],
                    "source_targets": {str(p): str(p.resolve()) for p in paths},
                    "calibration": asdict(calibration or Calibration()),
                    "created_at": datetime.now().astimezone().isoformat(),
                    "splits": {}, "provenance": [], "revision": 0}
        project = cls(root, manifest)
        project._write_manifest()
        return project

    def install_candidates(self, rows, calibration, previews, provenance):
        if not self.manifest.get("draft") or not self.stage3.empty:
            raise FileExistsError("This workspace already has candidates. Create a new attempt.")
        rows = validate_rows(rows)
        paths = self.source_paths
        if {Path(p).resolve() for p in rows["tif_path"]} - {p.resolve() for p in paths}:
            raise ValueError("Candidate TIFFs do not belong to this data workspace.")
        self.stage3 = rows
        if "stage3_decision" not in self.stage3:
            self.stage3["stage3_decision"] = "accept"
        self.calibration = calibration
        self.manifest.update(
            draft=False, calibration=asdict(calibration), provenance=provenance,
            source_targets={str(p): str(p.resolve()) for p in paths},
            preparation_previews=previews,
            splits={fov: "test" if fov in LEGACY_TEST_FOVS else "train"
                    for fov in rows["base_name"].unique()})
        self._save("prepare")

    def output_directory(self, kind):
        if kind not in ("gt_dataset", "reviewed_gt"):
            raise ValueError("Unknown preparation export kind.")
        path = self.root / kind
        if path.exists():
            path = self.root / f"{datetime.now():%Y%m%d_%H%M%S_%f}_{kind}"
        if path.exists():
            raise FileExistsError("Export folder already exists; retry with a new timestamp.")
        return path

    def record_export(self, result):
        path = Path(result["root"]).resolve()
        if not path.is_relative_to(self.root) or path == self.root:
            raise ValueError("Managed exports must stay inside the data workspace.")
        kind = "gt_dataset" if "train_samples" in result else "reviewed_gt"
        record = {"kind": kind, "path": str(path.relative_to(self.root)),
                  "revision": self.manifest["revision"],
                  "created_at": datetime.now().astimezone().isoformat()}
        self.manifest.setdefault("exports", []).append(record)
        self.manifest["latest_" + kind] = record["path"]
        self._write_manifest()

    @classmethod
    def create(cls, root, rows, calibration=None, final=None, provenance=None):
        rows = validate_rows(rows)
        final = validate_rows(final) if final is not None and not final.empty else pd.DataFrame()
        calibration = calibration or Calibration()
        root = new_directory(root)
        manifest = {"schema": 1, "calibration": asdict(calibration),
                    "created_at": datetime.now().astimezone().isoformat(),
                    "splits": {fov: "test" if fov in LEGACY_TEST_FOVS else "train"
                               for fov in rows["base_name"].unique()},
                    "provenance": provenance or [], "revision": 0}
        project = cls(root, manifest)
        project.stage3 = rows
        if "stage3_decision" not in project.stage3:
            project.stage3["stage3_decision"] = "accept"
        project.final = final
        project._save("import")
        if not final.empty:
            project.manifest["final_source_fingerprint"] = project.fingerprint()
            project._write_manifest()
        return project

    @classmethod
    def import_workspace(cls, source, destination, tiff_root):
        """Relocate into a new workspace, preserving the old workspace read-only."""
        source = Path(source).resolve()
        manifest = json.loads((source / "project.json").read_text())
        if manifest.get("schema") != 1:
            raise ValueError("Unsupported preparation workspace.")
        previous = cls(source, manifest)
        rows = validate_rows(previous.stage3, tiff_root)
        final = validate_rows(previous.final, tiff_root) if not previous.final.empty else None
        project = cls.create(destination, rows, previous.calibration, final,
                             provenance=[{"kind": "relocated_workspace",
                                          "manifest_sha256": hashlib.sha256(
                                              (source / "project.json").read_bytes()).hexdigest()}])
        history = source / "review"
        if history.is_dir():
            shutil.copytree(history, project.root / "imported_review_history")
        project.manifest["splits"] = previous.manifest["splits"].copy()
        project.manifest["split_configured"] = True
        project.manifest["final_source_fingerprint"] = "relocated-source-needs-recalibration"
        project._write_manifest()
        return project

    def _write_manifest(self):
        path = self.root / "project.json"
        staging = self.root / "project.pending"
        with staging.open("x") as handle:
            json.dump(self.manifest, handle, indent=2)
        staging.replace(path)

    def _save(self, action, details=None):
        folder = self.root / "review"
        folder.mkdir(exist_ok=True)
        recorded = [int(path.stem.rsplit("_", 1)[1]) for path in folder.iterdir()
                    if path.stem.rsplit("_", 1)[-1].isdigit()]
        revision = max([int(self.manifest["revision"])] + recorded) + 1
        for name, rows in (("stage3", self.stage3), ("final", self.final)):
            if rows.empty:
                continue
            path = folder / f"{name}_{revision:06d}.csv"
            with path.open("x") as handle:
                rows.to_csv(handle, index=False)
            self.manifest[name] = str(path.relative_to(self.root))
        event = {"revision": revision, "action": action, "details": details,
                 "timestamp": datetime.now().astimezone().isoformat()}
        with (folder / f"event_{revision:06d}.json").open("x") as handle:
            json.dump(event, handle, indent=2)
        self.manifest["revision"] = revision
        self._write_manifest()

    def fingerprint(self):
        for path in self.source_paths:
            if not path.is_file():
                raise FileNotFoundError(f"Source TIFF not found: {path}")
        rows = self.resolved_stage3()
        payload = rows[KEYS + ["tif_path", "x", "y", "stage3_decision",
                              "initial_focus_index"]].to_csv(index=False, float_format="%.6f")
        payload += json.dumps(asdict(self.calibration), sort_keys=True)
        sources = []
        for value in sorted(rows["tif_path"].astype(str).unique()):
            path = Path(value)
            stat = path.stat()
            sources.append({"path": value, "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
        payload += json.dumps(sources, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    @property
    def final_is_current(self):
        return (not self.final.empty and
                self.manifest.get("final_source_fingerprint") == self.fingerprint())

    def resolved_stage3(self):
        rows = self.stage3.copy()
        if "stage3_decision" not in rows:
            rows["stage3_decision"] = "accept"
        if not rows["stage3_decision"].isin(DECISIONS).all():
            raise ValueError("Invalid Stage-3 decisions.")
        rows["stage3_effective_accept"] = (rows["stage3_decision"] == "accept").astype(int)
        return rows

    def rows(self, stage="stage3"):
        if stage == "spatial":
            return self.rows("final" if not self.final.empty else "stage3")
        rows = (self.final.copy() if stage == "final" else self.resolved_stage3())
        if rows.empty:
            return rows
        rows["has_final_review"] = stage == "final"
        if stage == "final":
            rows["effective_decision"] = rows["gt_eligible"].map(
                lambda v: "accept" if true_value(v) else "reject")
            if "human_decision" in rows:
                override = rows.get("human_override", pd.Series(False, index=rows.index)).map(true_value)
                rows.loc[override, "effective_decision"] = rows.loc[override, "human_decision"]
            focuses = ("human_focus_index", "final_focus_index", "initial_focus_index")
            human_column = "human_override"
        else:
            rows["effective_decision"] = rows["stage3_decision"]
            focuses = ("stage3_human_focus_index", "initial_focus_index")
            human_column = "stage3_human_override"
        rows["display_focus_index"] = [
            next((float(row[k]) for k in focuses if finite(row.get(k))),
                 (int(row["num_frames"]) - 1) / 2)
            for row in rows.to_dict("records")]
        rows["decision_source"] = np.where(rows.get(
            human_column, pd.Series(False, index=rows.index)).map(true_value), "human", "automatic")
        rows["dataset_split"] = rows["base_name"].map(self.manifest["splits"])
        rows = spatial_columns(rows)
        if stage == "final":
            final_keys = set(rows[KEYS].itertuples(index=False, name=None))
            stage3 = self.rows("stage3")
            remaining = stage3[[key not in final_keys for key in stage3[KEYS].itertuples(
                index=False, name=None)]]
            if not remaining.empty:
                rows = pd.concat([rows, remaining], ignore_index=True, sort=False)
        return rows

    def save_review(self, key, stage, decision, focus_index, note="", reviewer=""):
        if decision not in DECISIONS:
            raise ValueError("Choose accept, reject or needs_review.")
        if stage not in ("stage3", "final"):
            raise ValueError("Unknown review stage.")
        if stage == "final" and not self.final_is_current:
            raise ValueError("Final calibration is stale. Run consensus + z-fix first.")
        rows = self.stage3 if stage == "stage3" else self.final
        mask = (rows["base_name"] == key[0]) & (rows["candidate_id"] == key[1])
        if mask.sum() != 1:
            raise KeyError("Candidate is not in this calibration stage. Review Stage 3, then rerun consensus + z-fix.")
        index = rows.index[mask][0]
        count = int(rows.at[index, "num_frames"])
        if not finite(focus_index) or not 0 <= float(focus_index) <= count - 1:
            raise ValueError("Focus must lie within the acquired z stack.")
        prefix = "stage3" if stage == "stage3" else "human"
        if stage == "stage3":
            if "stage3_decision" not in rows:
                rows["stage3_decision"] = "accept"
            rows.at[index, "stage3_decision"] = decision
            if "stage3_original_focus_index" not in rows:
                rows["stage3_original_focus_index"] = rows["initial_focus_index"]
            if decision == "accept":
                rows.at[index, "initial_focus_index"] = float(focus_index)
                rows.at[index, "lobe_center_index"] = float(focus_index)
            rows.at[index, "stage3_human_focus_index"] = float(focus_index)
            rows.at[index, "stage3_human_override"] = 1
        else:
            rows.at[index, "human_decision"] = decision
            rows.at[index, "human_focus_index"] = float(focus_index)
            rows.at[index, "human_override"] = 1
            accepted = decision == "accept"
            rows.at[index, "gt_eligible"] = int(accepted)
            rows.at[index, "final_decision"] = ("GT_ACCEPTED_HUMAN_OVERRIDE" if accepted else
                                               "REJECTED_HUMAN_OVERRIDE" if decision == "reject" else
                                               "PENDING_HUMAN_REVIEW")
            for name in ("final_focus_index", "final_focus_frame", "gt_frame_min",
                         "gt_frame_max", "gt_z_min_nm", "gt_z_max_nm"):
                rows.at[index, name] = np.nan
            rows.at[index, "n_gt_frames"] = 0
            if accepted:
                focus = float(focus_index)
                lo, hi = max(0, int(np.ceil(focus - 40))), min(count - 1, int(np.floor(focus + 40)))
                for name, value in {"final_focus_index": focus, "final_focus_frame": focus + 1,
                                    "gt_frame_min": lo + 1, "gt_frame_max": hi + 1,
                                    "n_gt_frames": hi - lo + 1,
                                    "gt_z_min_nm": (lo - focus) * self.calibration.z_step_nm,
                                    "gt_z_max_nm": (hi - focus) * self.calibration.z_step_nm}.items():
                    rows.at[index, name] = value
        rows.at[index, prefix + "_note"] = str(note)
        rows.at[index, prefix + "_reviewer"] = str(reviewer)
        rows.at[index, prefix + "_updated_at"] = datetime.now().astimezone().isoformat()
        self._save("review", {"key": list(key), "stage": stage, "decision": decision,
                              "focus_index": float(focus_index), "reviewer": str(reviewer)})

    def set_split(self, fov, split):
        if fov not in self.manifest["splits"] or split not in ("train", "test"):
            raise ValueError("Choose an existing field and a train/test split.")
        self.manifest["splits"][fov] = split
        self.manifest["split_configured"] = True
        self.manifest.pop("automatic_test_percent", None)
        self._save("split", {"field": fov, "split": split})

    def restore_initial_review(self, key, stage, reviewer=""):
        if stage not in ("stage3", "final"):
            raise ValueError("Unknown review stage.")
        if stage == "final" and not self.final_is_current:
            raise ValueError("Final calibration is stale.")
        rows = self.stage3 if stage == "stage3" else self.final
        if stage == "final" and self.manifest.get("calibration_run"):
            folder = self.root / self.manifest["calibration_run"]
            path = folder / "06_manual_review_all.csv"
            if not path.is_file():
                path = folder / "06_final_labels/06_manual_review_all.csv"
        else:
            saved = self.manifest.get("stages", {}).get("3", {})
            path = self.root / saved["path"] / "03_candidate_decisions.csv" if saved else (
                self.root / "review" / f"{stage}_000001.csv")
        baseline = pd.read_csv(path)
        match = baseline[(baseline["base_name"] == key[0]) & (baseline["candidate_id"] == key[1])]
        mask = (rows["base_name"] == key[0]) & (rows["candidate_id"] == key[1])
        if len(match) != 1 or mask.sum() != 1:
            raise ValueError("No initial review exists for this candidate / stage.")
        index = rows.index[mask][0]
        for column in rows.columns:
            rows.at[index, column] = match.iloc[0].get(column, np.nan)
        self._save("restore_initial", {"key": list(key), "stage": stage, "reviewer": reviewer})

    def fov_results(self):
        rows = self.resolved_stage3()
        if rows.empty:
            return {}
        accepted = rows[rows["stage3_effective_accept"].map(true_value)]
        result = {}
        for fov, subset in accepted.groupby("base_name", sort=False):
            records = subset.to_dict("records")
            result[str(fov)] = {"base_name": str(fov), "tif_path": records[0]["tif_path"],
                                "num_frames": int(records[0]["num_frames"]),
                                "candidates": records}
        return result

    def assign_automatic_split(self, test_percent=10):
        if not finite(test_percent) or not 0 < float(test_percent) < 100:
            raise ValueError("Held-out test percentage must be between 0 and 100.")
        if not self.final_is_current:
            raise ValueError("Compute current final labels before assigning the automatic split.")
        eligible = self.rows("final")
        eligible = eligible[eligible["has_final_review"].map(true_value) &
                            eligible["gt_eligible"].map(true_value)]
        if eligible.groupby("tif_path")["base_name"].nunique().gt(1).any():
            raise ValueError("A source TIFF has multiple field IDs; resolve these aliases before automatic splitting.")
        fields = sorted(eligible["base_name"].unique(), key=natural_key)
        if len(fields) < 2:
            raise ValueError("Dataset export needs accepted labels from at least two source TIFF fields. Inspect the final spatial review.")
        count = min(len(fields) - 1, max(1, int(np.ceil(len(fields) * float(test_percent) / 100))))
        indices = np.rint(np.linspace(len(fields) / count - 1, len(fields) - 1, count)).astype(int)
        held_out = {fields[index] for index in indices}
        self.manifest["splits"] = {
            field: "test" if field in held_out else "train"
            for field in self.manifest["splits"]}
        self.manifest["automatic_test_percent"] = float(test_percent)
        self.manifest["split_configured"] = True
        self._save("automatic_split", {"test_percent": float(test_percent),
                                       "test_fields": sorted(held_out, key=natural_key)})

    def install_final(self, rows, run_name, fingerprint):
        if fingerprint != self.fingerprint():
            raise ValueError("Stage-3 review changed during calibration.")
        self.final = validate_rows(rows)
        self.manifest["final_source_fingerprint"] = fingerprint
        self.manifest["calibration_run"] = run_name
        self._save("calibration", {"run": run_name})

    def next_run_directory(self):
        root = self.root / "runs"
        root.mkdir(exist_ok=True)
        for index in range(1, 1000000):
            path = root / f"calibration_{index:06d}"
            if not path.exists():
                return new_directory(path)
        raise RuntimeError("Too many calibration runs.")

    def summary(self):
        rows = self.rows()
        if rows.empty:
            return f"{len(self.source_paths)} source TIFFs · workspace ready · candidates not prepared"
        counts = rows["effective_decision"].value_counts()
        return (f"{len(rows)} candidates · {rows['base_name'].nunique()} fields · "
                f"{counts.get('accept', 0)} Stage-3 accepted · "
                f"final calibration {'current' if self.final_is_current else 'missing / stale'}")
