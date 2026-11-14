"""Explicit, non-destructive orchestration around the mature numerical steps."""

import re
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import tifffile

from . import algorithms, detection, diagnostics
from .images import natural_key
from .project import Calibration, DatasetProject, source_path

ARRAY_KEYS = {"expected_z_nm", "zfit_curve_nm", "zfit_correlation_curve",
              "zfit_used_mask", "zfit_local_mask"}


class CancelledError(RuntimeError):
    pass


def checkpoint(cancelled):
    if cancelled and cancelled():
        raise CancelledError("Cancelled at a safe checkpoint. Sources are unchanged.")


def prepare(paths, destination, calibration=None, progress=None, cancelled=None):
    """Detect all-z proposals and preserve the Stage-3 human gate."""
    paths = [source_path(path) for path in paths]
    if not paths or len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("Choose one or more distinct grayscale z-stack TIFFs.")
    destination = Path(destination).expanduser().resolve()
    project = None
    if destination.exists():
        if not (destination / "project.json").is_file():
            raise FileExistsError("Choose a new data workspace; existing folders are never reset.")
        project = DatasetProject.open(destination)
        if not project.manifest.get("draft") or set(project.source_paths) != set(paths):
            raise FileExistsError("This workspace is prepared or belongs to other TIFFs. Create a new attempt.")
        if any((destination / folder).exists() for folder in ("01_roi_detection", "02_lobe_symmetry")):
            raise FileExistsError("An incomplete preparation is preserved here. Create a new workspace to retry.")
    for path in paths:
        with tifffile.TiffFile(path) as handle:
            shape = handle.pages[0].shape
            if len(handle.pages) < 2 or len(shape) != 2 or any(page.shape != shape for page in handle.pages):
                raise ValueError(f"{path.name}: expected a multipage grayscale z stack.")
            if min(shape) < 704:
                raise ValueError(f"{path.name}: source image is smaller than the required 704 x 704 detector region.")
    parents = {path.parent for path in paths}
    if len(parents) != 1:
        raise ValueError("Choose TIFFs from one source folder for each data workspace.")
    calibration = calibration or (project.calibration if project is not None else Calibration())
    inventory = [(path.resolve(), path.stat().st_size, path.stat().st_mtime_ns) for path in paths]
    if project is None:
        project = DatasetProject.create_workspace(next(iter(parents)), destination, calibration, paths)
    project.calibration = calibration
    project.manifest["calibration"] = asdict(calibration)
    project._write_manifest()
    rows, proposals, audit = [], [], []
    previews = []
    names = set()
    for index, path in enumerate(sorted(paths, key=lambda p: natural_key(p.name)), 1):
        checkpoint(cancelled)
        match = re.search(r"_(\d+)$", path.stem)
        name = "F" + match.group(1) if match else path.stem
        if name in names:
            raise ValueError(f"Two TIFFs resolve to the field name {name}. Use distinct names.")
        names.add(name)
        if progress:
            progress(f"Detection {index}/{len(paths)}: {path.name}")
        with tifffile.TiffFile(path) as handle:
            if len(handle.pages) < 2 or any(len(p.shape) != 2 for p in handle.pages):
                raise ValueError(f"{path.name}: expected a multipage grayscale z stack.")
        stack = tifffile.imread(path)
        if stack.ndim != 3:
            raise ValueError(f"{path.name}: expected [z, y, x], not channels or time series.")
        tile_stats = detection.compute_tile_stack_normalization_stats(stack)
        candidates, projection, _ = algorithms.detect_all_z_candidates(stack, tile_stats, name)
        previews.extend(diagnostics.field_evidence(project.root, index, name, projection, candidates))
        project.manifest["preparation_previews"] = previews
        project._write_manifest()
        for candidate in candidates:
            common = {"base_name": name, "tif_path": str(path), "num_frames": len(stack)}
            proposals.append(dict(candidate, **common))
            if not candidate.get("stage1_passed", True):
                continue
            checkpoint(cancelled)
            result, track, estimate = algorithms.analyze_lobe_candidate(stack, candidate)
            result.update(common)
            rows.append(result)
            previews.extend(diagnostics.candidate_evidence(
                project.root, index, stack, result, track, estimate))
            for entry in estimate.get("a_shape_candidate_audit", []):
                audit.append(dict(entry, base_name=name, candidate_id=result["candidate_id"]))
        del stack
        project._write_manifest()
    checkpoint(cancelled)
    if inventory != [(path.resolve(), path.stat().st_size, path.stat().st_mtime_ns) for path in paths]:
        raise RuntimeError("Source TIFF metadata changed during preparation. Create a new attempt.")
    if not rows:
        raise ValueError("No candidates passed rough detection. Inspect saved FOV/proposal evidence, then start a new preparation attempt.")
    for folder, filename, frame in (
        ("01_roi_detection", "01_all_z_candidates.csv", pd.DataFrame(proposals)),
        ("02_lobe_symmetry", "02_lobe_track_metrics.csv", pd.DataFrame(rows)),
        ("02_lobe_symmetry", "02_a_shape_candidate_audit.csv", pd.DataFrame(audit)),
        ("03_lobe_filter", "03_candidate_decisions.csv", pd.DataFrame(rows)),
    ):
        parent = project.root / folder
        parent.mkdir(exist_ok=True)
        frame.to_csv(parent / filename, index=False)
    project.install_candidates(
        pd.DataFrame(rows), calibration, previews,
        [{"kind": "raw_tiff", "name": p.name, "bytes": p.stat().st_size} for p in paths])
    if progress:
        progress("Initial candidates saved. Optional review is available; saved automatic decisions can proceed to consensus + z correction.")
    return project


def calibrate(project, progress=None, cancelled=None):
    from .stages import options

    psf_settings = options(project, 4)
    results = project.fov_results()
    if not results:
        raise ValueError("No Stage-3 accepted candidates remain.")
    sizes = {value["num_frames"] for value in results.values()}
    if len(sizes) != 1:
        raise ValueError("Consensus requires equal-length z stacks. Select a compatible acquisition set.")
    if min(sizes) < 41:
        raise ValueError("Consensus shape clustering needs at least 41 acquired z planes.")
    checkpoint(cancelled)
    fingerprint = project.fingerprint()
    run = project.next_run_directory()
    stage4, stage5 = run / "04_consensus_psf", run / "05_psf_zfix"
    stage4.mkdir()
    stage5.mkdir()
    if progress:
        progress("Building robust consensus and leave-one-candidate-out validation…")
    consensus = algorithms.build_stage4_consensus(
        results, stage4, project.calibration.z_step_nm, **psf_settings)
    checkpoint(cancelled)
    if progress:
        progress(f"Consensus: {consensus['validation']['status']}. Evaluating local ±20-frame z-fix…")
    fits = algorithms.run_stage5_zfix(results, consensus, stage5, project.calibration.z_step_nm)
    checkpoint(cancelled)
    final = algorithms.finalize_stage6_decisions(fits, project.calibration.z_step_nm)
    rows = pd.DataFrame([{key: value for key, value in row.items() if key not in ARRAY_KEYS}
                         for row in final])
    stage6 = run / "06_final_labels"
    stage6.mkdir()
    rows.to_csv(stage6 / "06_manual_review_all.csv", index=False)
    rows[rows["gt_eligible"].astype(bool)].to_csv(stage6 / "06_final_gt.csv", index=False)
    project.manifest["calibration_previews"] = diagnostics.calibration_evidence(
        project.root, run, consensus, fits, final, z_step_nm=project.calibration.z_step_nm)
    project.manifest["calibration_psf_settings"] = psf_settings
    project.install_final(rows, str(run.relative_to(project.root)), fingerprint)
    if progress:
        progress("Final review ready. Failed calibration does not automatically create eligible GT.")
    return project


def run_to_dataset(project, *, test_percent=10, automatic_split=False,
                   recalibrate=False, progress=None, cancelled=None):
    """Continue saved decisions; never simulate successful calibration or discard reviews."""
    from .export import export_dataset, export_preview

    checkpoint(cancelled)
    if project.stage3.empty:
        raise ValueError("Prepare candidates before continuing the saved-review pipeline.")
    if recalibrate or not project.final_is_current:
        project = calibrate(project, progress, cancelled)
    checkpoint(cancelled)
    if automatic_split:
        project.assign_automatic_split(test_percent)
    summary = export_preview(project)
    if progress:
        progress(f"Final saved labels: {summary['accepted_beads']} accepted candidates; "
                 f"{summary['train']['fields']} train and {summary['test']['fields']} test fields.")
        progress("Exporting measured MAT crops and labels inside the data workspace.")
    result = export_dataset(project, project.output_directory("gt_dataset"),
                            progress=progress, cancelled=cancelled)
    project.record_export(result)
    if progress:
        progress(f"GT dataset ready: {result['root']}. Automatic quality gates remain in force; inspect the final spatial/PSF review.")
    return {"project": project, "export": result}


def run_full_pipeline(project, calibration, *, test_percent=10, progress=None, cancelled=None):
    if not project.manifest.get("draft"):
        raise FileExistsError("Start a full raw-data pass in a new data workspace.")
    if len(project.source_paths) < 2:
        raise ValueError("The automatic train/test pipeline needs at least two source TIFF fields; a field is never split between training and testing.")
    prepared = prepare(project.source_paths, project.root, calibration, progress, cancelled)
    return run_to_dataset(prepared, test_percent=test_percent, automatic_split=True,
                          progress=progress, cancelled=cancelled)
