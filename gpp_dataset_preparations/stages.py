"""Versioned, independently executable preparation stages."""

import hashlib
import json
import re
import copy
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from . import algorithms, detection, diagnostics
from .export import export_dataset
from .images import finite, true_value
from .pipeline import ARRAY_KEYS, checkpoint
from .project import LEGACY_TEST_FOVS, validate_rows


@dataclass(frozen=True)
class Parameter:
    key: str
    label: str
    default: float | int | str
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[str, ...] = ()


TITLES = ("1 · Detect ROIs", "2 · Lobes & focus", "3 · Initial filter",
          "4 · Empirical PSF", "5 · Z correction", "6 · Final filter",
          "7 · Spatial review", "8 · Dataset output")
RUNNABLE_STAGES = (1, 2, 3, 4, 5, 6, 8)
DESCRIPTIONS = (
    ("Full FOV / all-z projection", "Detected ROI bounding boxes",
     "All-z proposals; the established 704-pixel detector region and crop geometry are unchanged."),
    ("Selected source ROI", "Paired lobes, linked paths and initial middle frame",
     "Inspect separation and LoG strength curves. Strength is not calibrated photon flux."),
    ("All initially detected objects in their FOV", "Saved initial acceptance and middle frames",
     "Automatic rules and saved manual overrides determine which ROIs enter consensus."),
    ("Accepted initial ROIs across all FOVs", "Compatible ROIs and combined empirical PSF",
     "Inspect every input and its exclusion reason. Require agreement at every depth; choose Mean, Median or one Typical measured stack."),
    ("Accepted initial ROIs and the empirical reference", "All-ROI before/after overview and per-FOV image reports",
     "Correction is per ROI. Start with all DNA before/after; select a TIFF for its report and saved stage-6 decisions. Pending means review or a stage-6 run/rerun is needed."),
    ("Corrected ROIs and matching diagnostics", "Final acceptance, focus and usable label intervals",
     "Inspect errors and failure reasons; saved manual overrides remain explicitly recorded."),
    ("All-FOV spatial overlay", "DNA list and saved middle-frame previews",
     "Inspect all FOVs, save quick Accept/Reject decisions, or open the selected DNA for detailed middle-frame adjustment."),
    ("Whole-field train/test allocation", "Complete FineLocNet training and test dataset",
     "Tick Train or Test for each whole FOV. All accepted final labels are exported; no crop subsets."),
)
PARAMETERS = {
    1: (Parameter("minimum_frames", "Min. support (planes)", 10, 1, 10000),
        Parameter("minimum_relative_score", "Min. relative score", .35, .01, 1),
        Parameter("merge_distance", "Merge distance (px)", 6., .1, 30)),
    2: (Parameter("max_length", "Maximum lobe separation (px)", 24., 4, 60),
        Parameter("max_angle_from_vertical", "Maximum pair angle (degrees)", 20., 0, 90)),
    3: (Parameter("minimum_track_points", "Minimum linked observations", 0, 0, 10000),
        Parameter("minimum_balance", "Minimum median lobe balance", 0., 0, 1)),
    4: (Parameter("minimum_inliers", "Min. compatible ROIs", 3, 3, 10000),
        Parameter("correlation_minimum", "Min. shape correlation", .75, .01, 1),
        Parameter("per_depth_correlation_minimum", "Min. depth correlation",
                  detection.CONSENSUS_DEPTH_CORRELATION_MIN, .01, 1),
        Parameter("half_window_frames", "Depth ± (frames)", detection.CONSENSUS_HALF_WINDOW_FRAMES, 1, 10000),
        Parameter("aggregation", "Combine ROIs", detection.CONSENSUS_AGGREGATION,
                  choices=("mean", "median", "medoid"))),
    5: (Parameter("minimum_corr", "Minimum matching correlation", .85, .01, 1),
        Parameter("maximum_shift_nm", "Maximum retained shift (nm)", 750., 0, 10000)),
    6: (Parameter("median_error", "Maximum local median error (nm)", 100., 0, 10000),
        Parameter("p90_error", "Maximum local p90 error (nm)", 400., 0, 10000),
        Parameter("minimum_spearman", "Minimum local monotonicity", .95, 0, 1)),
    7: (),
    8: (Parameter("test_percent", "Held-out whole fields (%)", 10, 1, 99),),
}

PARAMETER_HELP = {
    "minimum_frames": "Minimum number of z planes supporting a persistent ROI proposal. A lower value admits less persistent detections; it does not mean consecutive frames.",
    "minimum_relative_score": "Minimum persistent proposal score relative to the strongest persistent proposal in that FOV. A higher threshold rejects weaker proposals.",
    "merge_distance": "Proposals closer than this distance in source pixels are merged so one DNA is not counted twice.",
    "max_length": "Largest allowed separation between the two lobes in a pair, in source pixels.",
    "max_angle_from_vertical": "Largest deviation of a lobe pair from the vertical image axis. Larger values admit more tilted pairs.",
    "minimum_track_points": "Minimum number of linked lobe-pair observations for automatic initial acceptance. Zero disables this extra filter.",
    "minimum_balance": "Minimum median weaker/stronger lobe intensity ratio along the linked path. One means balanced lobes; zero disables this extra filter.",
    "minimum_inliers": "At least this many accepted ROIs must cover the entire interval and agree with each other. Three is the scientific minimum, not a cap. All compatible inliers contribute for Mean/Median; Typical uses the group to choose one whole measured ROI stack.",
    "correlation_minimum": "Minimum pairwise whole-stack shape correlation across the requested PSF interval. The separate depth threshold must also pass at every individual depth, including the initial middle.",
    "per_depth_correlation_minimum": "Every pair of inliers must reach this shape correlation at EVERY requested depth, including the initial middle. Default 0.75. This prevents good whole-stack agreement from hiding a mismatched middle or another bad plane. Higher values are stricter and may reduce the compatible group.",
    "half_window_frames": "Half-range of the empirical PSF around each ROI's initial focus. The default ±40 frames gives 81 depth planes, or ±2000 nm at 50 nm per frame. Every retained ROI must contain valid signal throughout this interval. Larger ranges may exclude more ROIs; missing planes are never extrapolated. This does not change the separate dataset-label or local z-fit windows.",
    "aggregation": "Mean: average corresponding pixels of the compatible aligned stacks. Median: take their median at each corresponding pixel, not the median middle frame. Typical: use ONE whole measured stack most similar on average to its compatible peers (technical name: medoid), after the shared alignment, normalization and light smoothing. Never choose a different source ROI at different depths. Leave-one-ROI-out validation excludes the tested ROI and reselects the Typical source from the remaining group.",
    "minimum_corr": "Minimum correlation between an observed ROI plane and the empirical PSF for that depth match to be used.",
    "maximum_shift_nm": "Limit on the magnitude of the retained middle-frame correction. Larger proposed shifts are clipped to this bound; final quality gates still apply.",
    "median_error": "Largest allowed median absolute depth-matching error within the local focus window. Smaller values make final acceptance stricter.",
    "p90_error": "Largest allowed 90th-percentile absolute depth-matching error within the local focus window.",
    "minimum_spearman": "Minimum Spearman rank correlation between nominal and fitted local depth. Near one means fitted depth increases consistently with scan depth.",
    "test_percent": "Automatic allocation target for whole TIFF fields, not individual crops. At least one accepted field is kept in each split. Manual table assignments take precedence.",
}


def field_name(path):
    match = re.search(r"_(\d+)$", Path(path).stem)
    return "F" + match.group(1) if match else Path(path).stem


def ensure_stage_order(project):
    """Upgrade active metadata only; preserve historical versions and their original paths."""
    version = project.manifest.get("stage_layout", 1)
    if version == 2:
        return
    if version != 1:
        raise ValueError(f"Unsupported preparation stage layout: {version}")
    for name in ("stages", "stage_options"):
        values = project.manifest.get(name, {})
        if "7" in values and "8" in values:
            raise ValueError("Workspace contains conflicting dataset-stage records.")
    for name in ("stages", "stage_options"):
        values = project.manifest.get(name, {})
        if "7" in values:
            values["8"] = values.pop("7")
    for name in ("stage_attempt", "stage_error"):
        if project.manifest.get(name, {}).get("stage") == 7:
            project.manifest[name]["stage"] = 8
    if project.manifest.get("running_stage") == 7:
        project.manifest["running_stage"] = 8
    project.manifest["stage_layout"] = 2


def previous_stage(stage):
    return 6 if stage == 8 else stage - 1


def options(project, stage):
    ensure_stage_order(project)
    result = {spec.key: spec.default for spec in PARAMETERS[stage]}
    saved = dict(project.manifest.get("stage_options", {}).get(str(stage), {}))
    if stage == 4:
        saved.pop("support_fraction", None)
    if set(saved) - set(result):
        raise ValueError("Saved stage settings contain unsupported parameters.")
    result.update(saved)
    for spec in PARAMETERS[stage]:
        value = result[spec.key]
        if isinstance(spec.default, str):
            if not isinstance(value, str) or value not in spec.choices:
                raise ValueError(f"{spec.label} must be one of: {', '.join(spec.choices)}.")
            continue
        if spec.minimum is None or spec.maximum is None:
            raise ValueError(f"{spec.label} requires numeric bounds.")
        if not finite(value) or not spec.minimum <= value <= spec.maximum:
            raise ValueError(f"{spec.label} must be within {spec.minimum:g}–{spec.maximum:g}.")
        if isinstance(spec.default, int) and int(value) != value:
            raise ValueError(f"{spec.label} must be an integer.")
        result[spec.key] = int(value) if isinstance(spec.default, int) else float(value)
    return result


def source_signature(project):
    values = [(str(p), str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns)
              for p in project.source_paths]
    return hashlib.sha256(json.dumps([values, asdict(project.calibration)],
                                    sort_keys=True).encode()).hexdigest()


def record(project, stage):
    ensure_stage_order(project)
    if stage == 7:
        return None
    saved = project.manifest.get("stages", {}).get(str(stage))
    if saved is not None:
        return saved
    root = project.root
    legacy = {1: root / "01_roi_detection", 2: root / "02_lobe_symmetry",
              3: root / "review"}
    calibration = project.manifest.get("calibration_run")
    if calibration:
        legacy.update({4: root / calibration / "04_consensus_psf",
                       5: root / calibration / "05_psf_zfix",
                       6: root / calibration / "06_final_labels"})
    elif not project.final.empty:
        legacy[6] = (root / project.manifest["final"]).parent
    if stage == 8 and project.manifest.get("latest_gt_dataset"):
        legacy[8] = root / project.manifest["latest_gt_dataset"]
    path = legacy.get(stage)
    if path is None or not path.is_dir() or stage == 3 and project.stage3.empty:
        return None
    result = {"path": str(path.relative_to(root)), "legacy": True}
    if stage in (4, 5, 6):
        result["review_fingerprint"] = project.manifest.get("final_source_fingerprint")
    if stage == 4 and project.manifest.get("calibration_psf_settings"):
        result["settings"] = project.manifest["calibration_psf_settings"]
    return result


def status(project, stage):
    return statuses(project)[stage]


def statuses(project):
    if project is None:
        return {stage: "Not run" for stage in range(1, 9)}
    ensure_stage_order(project)
    signature = source_signature(project)
    fingerprint = project.fingerprint() if not project.stage3.empty else None
    current = not project.final.empty and project.manifest.get("final_source_fingerprint") == fingerprint
    result = {}
    for stage in RUNNABLE_STAGES:
        saved = record(project, stage)
        if saved is None:
            result[stage] = "Not run"
            continue
        stale = (saved.get("stale") or saved.get("settings", options(project, stage)) != options(project, stage)
                 or saved.get("source_signature", signature) != signature
                 or 4 <= stage <= 6 and saved.get("review_fingerprint", fingerprint) != fingerprint
                 or stage >= 6 and not current)
        if stage == 4 and not {"aggregation", "half_window_frames", "per_depth_correlation_minimum"} <= set(saved.get("settings", {})):
            stale = True
        if stage > 4 and result.get(4) == "Needs rerun":
            stale = True
        if stage == 8:
            exports = [entry for entry in project.manifest.get("exports", []) if entry["kind"] == "gt_dataset"]
            stale = stale or bool(exports and exports[-1]["revision"] != project.manifest["revision"])
        if stage > 1 and result[previous_stage(stage)] != "Complete" and not saved.get("legacy"):
            stale = True
        result[stage] = "Needs rerun" if stale else "Complete"
    result[7] = result[6]
    return result


def invalidate(project, first):
    saved = project.manifest.setdefault("stages", {})
    for stage in RUNNABLE_STAGES:
        if stage < first:
            continue
        previous = record(project, stage)
        if previous is not None:
            saved[str(stage)] = dict(previous, stale=True)
    if first <= 6:
        project.manifest["final_source_fingerprint"] = f"stale-after-stage-{first}"


def set_options(project, stage, values):
    if set(values) != {spec.key for spec in PARAMETERS[stage]}:
        raise ValueError("Stage settings do not match the supported parameters.")
    before = options(project, stage)
    previous = project.manifest.setdefault("stage_options", {}).get(str(stage))
    project.manifest["stage_options"][str(stage)] = dict(values)
    try:
        checked = options(project, stage)
    except ValueError:
        if previous is None:
            project.manifest["stage_options"].pop(str(stage))
        else:
            project.manifest["stage_options"][str(stage)] = previous
        raise
    if before != checked:
        project.manifest["stage_options"][str(stage)] = checked
        invalidate(project, stage)
        if stage == 8 and project.manifest.get("automatic_test_percent") is not None:
            project.manifest["split_configured"] = False
        project._save("stage_settings", {"stage": stage, "settings": checked})


def directory(project, stage):
    saved = record(project, stage)
    if saved is None:
        raise ValueError(f"Run step {stage} first.")
    path = (project.root / saved["path"]).resolve()
    if not path.is_relative_to(project.root):
        raise ValueError("Stage artifacts must remain inside the workspace.")
    return path


def table(project, stage):
    if stage == 3:
        return project.rows("stage3")
    if stage in (6, 7, 8):
        return project.rows("final") if not project.final.empty else pd.DataFrame()
    names = {1: "01_all_z_candidates.csv", 2: "02_lobe_track_metrics.csv",
             4: "04_calibration_candidates.csv", 5: "05_all_dna_zfit.csv"}
    if record(project, stage) is None:
        return pd.DataFrame()
    path = directory(project, stage) / names[stage]
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def load_consensus(project):
    folder = directory(project, 4)
    validation = pd.read_csv(folder / "04_consensus_validation.csv").iloc[0].to_dict()
    result = {"passed": true_value(validation["passed"]), "validation": validation}
    path = folder / "04_consensus_psf.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            result["spline"] = {name: data[name].copy() for name in
                                ("psf_volume", "z_axis_nm", "support_counts")}
            for name in ("aggregation", "half_window_frames", "fixed_cohort",
                         "per_depth_correlation_minimum", "n_reference_rois"):
                if name in data:
                    result["spline"][name] = data[name].item()
            for name in ("inlier_sources", "reference_sources"):
                if name in data:
                    result["spline"][name] = data[name].copy()
    elif result["passed"]:
        raise FileNotFoundError("The saved validated PSF is missing. Rerun step 4 before matching.")
    return result


def load_fits(project, *, field=None):
    folder = directory(project, 5)
    rows = table(project, 5).to_dict("records")
    selected = []
    for index, row in enumerate(rows):
        if field is not None and row["base_name"] != field:
            continue
        path = folder / f"curves_{index:05d}.npz"
        if path.is_file():
            with np.load(path, allow_pickle=False) as data:
                row.update({name: data[name].copy() for name in ARRAY_KEYS})
        else:
            row.update({name: np.asarray([]) for name in ARRAY_KEYS})
        selected.append(row)
    return selected


def previews(project, stage):
    saved = record(project, stage)
    if saved and "previews" in saved:
        return saved["previews"]
    entries = [dict(entry) for key in ("preparation_previews", "calibration_previews")
               for entry in project.manifest.get(key, [])
               if entry["stage"] in ((2, 3) if stage == 2 else (stage,))]
    tables = {}
    for entry in entries:
        if entry.get("field") is not None:
            continue
        path = Path(entry["path"])
        field = next((re.fullmatch(r"field_(\d+)", part) for part in path.parts
                      if re.fullmatch(r"field_(\d+)", part)), None)
        if field:
            index = int(field.group(1)) - 1
            sources = project.source_paths
            if not 0 <= index < len(sources):
                raise ValueError(f"Saved preview has an invalid source field index: {path}")
            entry["field"] = field_name(sources[index])
            if stage == 1:
                entry["role"] = "output" if path.stem == "rough_proposals" else "input"
            candidate = re.fullmatch(r"B(\d+)_(pairing|focus)", path.stem)
            if candidate:
                entry.update(candidate_id=int(candidate.group(1)), role=candidate.group(2))
        elif stage == 5:
            if path.stem == "05_zfit_before_after":
                entry["role"] = "overview"
                continue
            fit = re.fullmatch(r"object_(\d+)_zfix", path.stem)
            if fit:
                parent = project.root / path.parent
                if parent not in tables:
                    tables[parent] = pd.read_csv(parent / "05_all_dna_zfit.csv")
                row = tables[parent].iloc[int(fit.group(1)) - 1]
                entry.update(field=str(row["base_name"]), candidate_id=int(row["candidate_id"]), role="fit")
    return entries


def _keep_reviews(project, rows, old, stage):
    if old.empty:
        return
    prefix = "stage3" if stage == 3 else "human"
    flag = prefix + "_human_override" if stage == 3 else "human_override"
    for row in old.to_dict("records"):
        if not true_value(row.get(flag, False)):
            continue
        key = (row["base_name"], int(row["candidate_id"]))
        if not ((rows["base_name"] == key[0]) & (rows["candidate_id"] == key[1])).any():
            continue
        decision = row.get("stage3_decision" if stage == 3 else "human_decision")
        focus = row.get("stage3_human_focus_index" if stage == 3 else "human_focus_index")
        project.save_review(key, "stage3" if stage == 3 else "final", decision, focus,
                            row.get(prefix + "_note", ""), row.get(prefix + "_reviewer", ""))


def verify_sources(project, signature, exported=None):
    try:
        if source_signature(project) != signature:
            raise RuntimeError("Source TIFFs changed during this step; its outputs are not installed.")
    except (OSError, ValueError, RuntimeError) as error:
        if exported:
            folder = Path(exported["root"])
            (folder / "export.json").rename(folder / "EXPORT_INVALID.json")
            (folder / "EXPORT_INCOMPLETE.txt").write_text(f"Input validation failed: {error}\n")
        raise


def run_stage(project, stage, progress=None, cancelled=None):
    if stage not in RUNNABLE_STAGES:
        raise ValueError("Run a processing stage (1–6 or 8); stage 7 is spatial review.")
    prior = previous_stage(stage)
    if stage > 1 and status(project, prior) != "Complete":
        raise ValueError(f"Step {prior} is missing or stale. Run it before step {stage}.")
    checkpoint(cancelled)
    signature = source_signature(project)
    settings = options(project, stage)
    for existing in RUNNABLE_STAGES:
        inherited = record(project, existing)
        if inherited is not None:
            project.manifest.setdefault("stages", {}).setdefault(str(existing), inherited)
    previous = record(project, stage)
    old_initial, old_final = project.stage3.copy(), project.final.copy()
    upstream = record(project, prior) if stage > 1 else None
    keep_manual = previous is not None and previous.get("upstream") == (upstream or {}).get("path")
    names = ("roi_detection", "lobe_analysis", "initial_filter", "empirical_psf",
             "z_correction", "final_filter", "spatial_review", "dataset")
    folder = project.root / "stages" / f"{stage:02d}_{names[stage - 1]}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True, exist_ok=False)
    invalidate(project, stage)
    project.manifest.setdefault("stages", {}).setdefault(
        str(stage), {"path": str(folder.relative_to(project.root)), "stale": True})
    project.manifest["stage_attempt"] = {"stage": stage, "path": str(folder.relative_to(project.root))}
    project.manifest["running_stage"] = stage
    project.manifest.pop("stage_error", None)
    project._write_manifest()
    if progress:
        progress(f"Step {stage}/8: {TITLES[stage - 1]} — {folder.name}")
    entries, exported = [], None
    if stage == 1:
        rows, names = [], set()
        for index, path in enumerate(project.source_paths, 1):
            checkpoint(cancelled)
            name = field_name(path)
            if name in names:
                raise ValueError(f"Duplicate field identity {name}; use distinct source filenames.")
            names.add(name)
            with tifffile.TiffFile(path) as handle:
                shape = handle.pages[0].shape
                if len(shape) != 2 or min(shape) < 704 or len(handle.pages) < 2:
                    raise ValueError(f"{path.name}: need grayscale z pages at least 704 x 704.")
            stack = tifffile.imread(path)
            if stack.ndim != 3:
                raise ValueError(f"{path.name}: expected a grayscale [z,y,x] stack.")
            proposals, projection, _ = algorithms.detect_all_z_candidates(
                stack, detection.compute_tile_stack_normalization_stats(stack), name, **settings)
            np.save(folder / f"projection_{index:03d}.npy", projection, allow_pickle=False)
            for row in proposals:
                rows.append(dict(row, base_name=name, tif_path=str(path), num_frames=len(stack)))
            entries.extend(diagnostics.field_evidence(folder, index, name, projection, proposals, flat=True))
            if progress:
                progress(f"ROI detection {index}/{len(project.source_paths)}: {name}, {len(proposals)} proposals")
        if not rows:
            raise ValueError("No ROI proposals found. Inspect input data and detector settings.")
        pd.DataFrame(rows).to_csv(folder / "01_all_z_candidates.csv", index=False)
    elif stage == 2:
        candidates = table(project, 1)
        rows = []
        for index, (field, group) in enumerate(candidates.groupby("base_name", sort=False), 1):
            stack = tifffile.imread(group.iloc[0]["tif_path"])
            for candidate in group.to_dict("records"):
                checkpoint(cancelled)
                if not true_value(candidate.get("stage1_passed", True)):
                    continue
                row, track, estimate = algorithms.analyze_lobe_candidate(stack, candidate, **settings)
                rows.append(row)
                evidence = diagnostics.candidate_evidence(folder, index, stack, row, track, estimate, flat=True)
                for entry in evidence:
                    entry["stage"] = 2
                entries.extend(evidence)
            if progress:
                progress(f"Lobe analysis: {field}")
        if not rows:
            raise ValueError("No proposals passed stage 1. Adjust detection before lobe analysis.")
        pd.DataFrame(rows).to_csv(folder / "02_lobe_track_metrics.csv", index=False)
    elif stage == 3:
        rows = validate_rows(table(project, 2))
        passed = pd.Series(True, index=rows.index)
        if settings["minimum_track_points"] > 0:
            passed &= rows["track_points"] >= settings["minimum_track_points"]
        if settings["minimum_balance"] > 0:
            passed &= rows["median_lobe_balance"] >= settings["minimum_balance"]
        rows["stage3_decision"] = np.where(passed, "accept", "reject")
        rows["stage3_auto_reason"] = np.where(passed, "automatic_rules_passed", "track_or_balance_rule")
        verify_sources(project, signature)
        project.stage3 = rows
        project.manifest["draft"] = False
        project.manifest["splits"] = {
            field: project.manifest["splits"].get(field, "test" if field in LEGACY_TEST_FOVS else "train")
            for field in rows["base_name"].unique()}
        project._save("initial_filter", {"run": str(folder.relative_to(project.root))})
        if keep_manual:
            _keep_reviews(project, rows, old_initial, 3)
        project.stage3.to_csv(folder / "03_candidate_decisions.csv", index=False)
    elif stage == 4:
        results = project.fov_results()
        sizes = {row["num_frames"] for row in results.values()}
        if not results or len(sizes) != 1 or min(sizes) < 41:
            raise ValueError("Consensus needs accepted ROIs with compatible, equal-length scans of at least 41 planes.")
        consensus = algorithms.build_stage4_consensus(
            results, folder, project.calibration.z_step_nm, **settings)
        # Also persist returned artifacts when a numerical backend supplies them in memory.
        pd.DataFrame([consensus["validation"]]).to_csv(folder / "04_consensus_validation.csv", index=False)
        if consensus.get("spline") is not None and not (folder / "04_consensus_psf.npz").exists():
            np.savez_compressed(folder / "04_consensus_psf.npz", **{
                key: consensus["spline"][key] for key in (
                    "psf_volume", "z_axis_nm", "support_counts", "aggregation",
                    "half_window_frames", "fixed_cohort", "per_depth_correlation_minimum",
                    "n_reference_rois", "reference_sources", "inlier_sources") if key in consensus["spline"]})
        entries = diagnostics.calibration_evidence(project.root, folder, consensus, [], [], stages=(4,), flat=True)
    elif stage == 5:
        fits = algorithms.run_stage5_zfix(
            project.fov_results(), load_consensus(project), folder, project.calibration.z_step_nm,
            minimum_corr=settings["minimum_corr"])
        proposals = []
        for index, row in enumerate(fits):
            np.savez_compressed(folder / f"curves_{index:05d}.npz", **{key: row[key] for key in ARRAY_KEYS})
            shift = float(np.clip(row.get("zfix_proposed_shift_nm", 0),
                                  -settings["maximum_shift_nm"], settings["maximum_shift_nm"]))
            proposal = dict(row, zfit_applied_shift_nm=shift,
                            final_focus_index=row["initial_focus_index"] - shift / project.calibration.z_step_nm,
                            final_decision="Proposed correction; final filtering in step 6")
            proposals.append(proposal)
            row["proposed_focus_index"] = proposal["final_focus_index"] if row["stage5_status"] == "ZFIX_COMPUTED" else np.nan
            row["proposed_retained_shift_nm"] = shift
        pd.DataFrame([{k: v for k, v in row.items() if k not in ARRAY_KEYS} for row in fits]).to_csv(
            folder / "05_all_dna_zfit.csv", index=False)
        entries = diagnostics.calibration_evidence(
            project.root, folder, {}, fits, proposals, stages=(5,), flat=True,
            z_step_nm=project.calibration.z_step_nm)
    elif stage == 6:
        fits = load_fits(project)
        final = algorithms.finalize_stage6_decisions(
            fits, project.calibration.z_step_nm,
            maximum_shift_nm=options(project, 5)["maximum_shift_nm"], **settings)
        rows = pd.DataFrame([{k: v for k, v in row.items() if k not in ARRAY_KEYS} for row in final])
        rows.to_csv(folder / "06_manual_review_all.csv", index=False)
        verify_sources(project, signature)
        project.install_final(rows, str(folder.relative_to(project.root)), project.fingerprint())
        if keep_manual:
            _keep_reviews(project, rows, old_final, 6)
        entries = diagnostics.calibration_evidence(project.root, folder, {}, [], final, stages=(6,), flat=True)
    else:
        if not project.manifest.get("split_configured"):
            project.assign_automatic_split(settings["test_percent"])
        exported = export_dataset(project, folder / "gt_dataset",
                                  progress=progress, cancelled=cancelled)
    if stage != 8:
        checkpoint(cancelled)
    verify_sources(project, signature, exported)
    if exported:
        project.record_export(exported)
    # Writers rooted at the stage folder return local paths; normalize to the workspace.
    for entry in entries:
        if not (project.root / entry["path"]).is_file():
            entry["path"] = str((folder / entry["path"]).relative_to(project.root))
    saved = {"path": str(folder.relative_to(project.root)), "settings": settings,
             "source_signature": signature, "upstream": (upstream or {}).get("path"),
             "previews": entries, "stale": False}
    if 4 <= stage <= 6:
        saved["review_fingerprint"] = project.fingerprint()
    project.manifest.setdefault("stages", {})[str(stage)] = saved
    project.manifest.pop("running_stage", None)
    project.manifest.setdefault("stage_history", []).append({"stage": stage, **saved})
    (folder / "stage.json").write_text(json.dumps({"stage": stage, **saved}, indent=2))
    project._write_manifest()
    if progress:
        progress(f"Step {stage}/8 complete. Saved version: {folder.name}")
    return {"project": project, "stage": stage, "export": exported}


def preview_stage(project, stage, values, destination, progress=None, cancelled=None):
    """Run on an isolated copy; no settings, reviews or exports are installed in the workspace."""
    if stage not in RUNNABLE_STAGES:
        raise ValueError("Stage 7 is spatial review; choose a processing stage to preview.")
    snapshot = copy.copy(project)
    snapshot.root = Path(destination).resolve()
    snapshot.root.mkdir(parents=True, exist_ok=True)
    snapshot.manifest = copy.deepcopy(project.manifest)
    snapshot.stage3, snapshot.final = project.stage3.copy(), project.final.copy()
    snapshot.manifest.pop("latest_gt_dataset", None)
    snapshot.manifest["exports"] = []
    snapshot.manifest["stages"] = {}
    remapped = {}
    for previous in RUNNABLE_STAGES:
        if previous > stage:
            continue
        saved = record(project, previous)
        if saved is None:
            continue
        checkpoint(cancelled)
        relative = Path("inputs") / str(previous)
        if progress:
            progress(f"Preview: reading saved stage {previous}/{stage} inputs")
        shutil.copytree(directory(project, previous), snapshot.root / relative,
                        ignore=shutil.ignore_patterns("gt_dataset", "data_train", "data_test"))
        remapped[saved["path"]] = str(relative)
        snapshot.manifest["stages"][str(previous)] = dict(
            saved, path=str(relative), upstream=remapped.get(saved.get("upstream"), saved.get("upstream")), previews=[])
    set_options(snapshot, stage, values)
    if stage == 8:
        if not snapshot.manifest.get("split_configured"):
            snapshot.assign_automatic_split(values["test_percent"])
        return {"project": snapshot, "stage": stage, "export": None}
    return run_stage(snapshot, stage, progress, cancelled)


def run_remaining(project, first=1, progress=None, cancelled=None):
    if first not in range(1, 9):
        raise ValueError("Choose a starting stage from 1 to 8.")
    result = None
    for stage in RUNNABLE_STAGES:
        if stage >= first:
            result = run_stage(project, stage, progress, cancelled)
    return result
