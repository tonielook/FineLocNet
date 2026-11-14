"""Original bead-crop GT/MAT formats, with new-directory-only output safety."""

import hashlib
import json
import shutil
from dataclasses import asdict

import numpy as np
import pandas as pd
import scipy.io as sio
import tifffile

from .algorithms import all_z_projection
from . import detection
from .images import finite, natural_key, true_value
from .pipeline import checkpoint
from .project import new_directory

CROP_SIZE = 176
FLUX_TARGET_P90 = 800.0


def bead_crop_bounds(image_shape, x_pos, y_pos, crop_size=CROP_SIZE):
    height, width = map(int, image_shape[-2:])
    if min(height, width) < crop_size:
        raise ValueError("Source image is smaller than the fixed 176×176 bead crop.")
    col = int(round(float(x_pos))) - crop_size // 2
    row = int(round(float(y_pos))) - crop_size // 2
    col, row = min(max(col, 0), width - crop_size), min(max(row, 0), height - crop_size)
    return row, row + crop_size, col, col + crop_size


def bead_flux_contrast(stack, row):
    """Established local top-k contrast / selected crop-stack std."""
    projection = all_z_projection(stack)
    x, y = float(row["x"]), float(row["y"])
    r0, r1, c0, c1 = bead_crop_bounds(stack.shape, x, y)
    lo, hi = int(row["gt_frame_min"]) - 1, int(row["gt_frame_max"])
    std = max(float(np.asarray(stack[lo:hi, r0:r1, c0:c1], dtype=np.float64).std()), 1e-9)
    half = detection.FIXED_CANDIDATE_BG_OUTER_RADIUS + 1
    xi, yi = int(round(x)), int(round(y))
    pr0, pr1 = max(0, yi - half), min(projection.shape[0], yi + half + 1)
    pc0, pc1 = max(0, xi - half), min(projection.shape[1], xi + half + 1)
    patch = projection[pr0:pr1, pc0:pc1]
    yy, xx = np.mgrid[pr0:pr1, pc0:pc1]
    radius = np.hypot(xx - x, yy - y)
    signal = patch[radius <= detection.FIXED_CANDIDATE_INNER_RADIUS]
    background = patch[(radius >= detection.FIXED_CANDIDATE_BG_INNER_RADIUS) &
                       (radius <= detection.FIXED_CANDIDATE_BG_OUTER_RADIUS)]
    contrast = (max(0, float(np.percentile(signal, 99) - np.median(background)))
                if signal.size and background.size >= 20 else 0)
    return contrast / std


def selected_gt(project, keys=None):
    if not project.final_is_current:
        raise ValueError("Final GT is missing or stale. Recompute consensus + z-fix before exporting.")
    rows = project.rows("final")
    rows = rows[rows["has_final_review"].map(true_value) &
                rows["gt_eligible"].map(true_value)].copy()
    if keys is not None:
        keys = set(keys)
        rows = rows[[tuple(key) in keys for key in rows[["base_name", "candidate_id"]].itertuples(
            index=False, name=None)]]
    if rows.empty:
        raise ValueError("No accepted final GT candidates are selected.")
    for row in rows.to_dict("records"):
        for name in ("final_focus_index", "gt_frame_min", "gt_frame_max"):
            if not finite(row.get(name)):
                raise ValueError(f"{row['base_name']} B{row['candidate_id']:02d}: invalid {name}.")
        lo, hi = float(row["gt_frame_min"]), float(row["gt_frame_max"])
        if lo != int(lo) or hi != int(hi) or not 1 <= lo <= hi <= int(row["num_frames"]):
            raise ValueError("GT frame limits must be 1-based integers within the acquired stack.")
        focus = float(row["final_focus_index"])
        if max(abs(lo - 1 - focus), abs(hi - 1 - focus)) > 40 + 1e-8:
            raise ValueError("GT frame interval exceeds the original ±40-frame label range.")
        bead_crop_bounds((row["frame_height"], row["frame_width"]), row["x"], row["y"])
    return rows


def export_preview(project, keys=None, dataset=True):
    rows = selected_gt(project, keys)
    summary = {}
    for split in ("train", "test"):
        subset = rows[rows["dataset_split"] == split]
        summary[split] = {"fields": subset["base_name"].nunique(), "beads": len(subset),
                          "samples": int((subset["gt_frame_max"] - subset["gt_frame_min"] + 1).sum())}
        if dataset and subset.empty:
            raise ValueError(f"The {split} split has no accepted GT. Assign at least one complete field to each split.")
    summary["accepted_beads"] = len(rows)
    contributors = selected_gt(project)
    contributors = contributors[contributors["base_name"].isin(rows["base_name"])]
    summary["label_contributor_beads"] = len(contributors)
    summary["clean_noise_identical"] = True
    return summary


def _review_exports(project, root, accepted):
    folder = root / "06_final_labels"
    folder.mkdir()
    project.final.to_csv(folder / "06_manual_review_all.csv", index=False)
    accepted.to_csv(folder / "06_final_gt.csv", index=False)
    accepted.to_csv(root / "effective_gt_snapshot.csv", index=False)
    feedback = root / "review_tables"
    feedback.mkdir()
    project.resolved_stage3().to_csv(feedback / "stage3_resolved_candidates.csv", index=False)
    project.final.to_csv(feedback / "resolved_all_candidates.csv", index=False)
    shutil.copytree(project.root / "review", root / "review_history")
    previous = project.root / "imported_review_history"
    if previous.is_dir():
        shutil.copytree(previous, root / "review_history/imported_previous_history")
    provenance = []
    for path in sorted(p for p in (root / "review_history").rglob("*") if p.is_file()):
        provenance.append({"role": path.stem, "path": str(path.relative_to(root)),
                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    pd.DataFrame(provenance).to_csv(root / "review_provenance.csv", index=False)


def export_gt(project, destination, keys=None):
    accepted = selected_gt(project, keys)
    root = new_directory(destination)
    _review_exports(project, root, accepted)
    (root / "export.json").write_text(json.dumps({
        "kind": "reviewed_gt_tables", "calibration": asdict(project.calibration),
        "stage3_fingerprint": project.fingerprint(), "accepted_beads": len(accepted)
    }, indent=2))
    return {"accepted_beads": len(accepted), "root": str(root)}


def export_dataset(project, destination, keys=None, progress=None, cancelled=None):
    """Preserve the original measured-data baseline; no simulated noise is invented."""
    preview = export_preview(project, keys)
    primary_rows = selected_gt(project, keys)
    accepted = selected_gt(project)
    accepted = accepted[accepted["base_name"].isin(primary_rows["base_name"])]
    source_fingerprint = project.fingerprint()
    checkpoint(cancelled)
    root = new_directory(destination)
    try:
        _review_exports(project, root, accepted)
        paths = {split: root / ("data_" + split) for split in ("train", "test")}
        for path in paths.values():
            (path / "clean").mkdir(parents=True)
            (path / "noise").mkdir()
        by_fov = {fov: subset.to_dict("records") for fov, subset in accepted.groupby("base_name")}
        primary_by_fov = {fov: subset.to_dict("records") for fov, subset in primary_rows.groupby("base_name")}
        raw_flux = {}
        for fov in sorted(by_fov, key=natural_key):
            checkpoint(cancelled)
            if progress:
                progress(f"Measuring original flux proxy: {fov}")
            stack = tifffile.imread(by_fov[fov][0]["tif_path"])
            for row in by_fov[fov]:
                raw_flux[(fov, row["candidate_id"])] = bead_flux_contrast(stack, row)
        positive = np.asarray([value for value in raw_flux.values() if value > 0])
        reference = float(np.percentile(positive, 90)) if positive.size else 1.0
        scale = FLUX_TARGET_P90 / max(reference, 1e-9)
        labels, metadata = {"train": [], "test": []}, {"train": [], "test": []}
        sample_rows, norm_rows = [], []
        next_id = {"train": 1, "test": 1}
        for fov in sorted(by_fov, key=natural_key):
            checkpoint(cancelled)
            stack = tifffile.imread(by_fov[fov][0]["tif_path"])
            emitters = sorted(by_fov[fov], key=lambda row: row["candidate_id"])
            split = project.manifest["splits"][fov]
            if progress:
                progress(f"Writing {split} crops: {fov}")
            for primary in sorted(primary_by_fov[fov], key=lambda row: row["candidate_id"]):
                checkpoint(cancelled)
                r0, r1, c0, c1 = bead_crop_bounds(stack.shape, primary["x"], primary["y"])
                lo, hi = int(primary["gt_frame_min"]) - 1, int(primary["gt_frame_max"])
                raw = np.asarray(stack[lo:hi, r0:r1, c0:c1], dtype=np.float64)
                mean, std = float(raw.mean()), max(float(raw.std()), 1e-9)
                norm_rows.append({"base_name": fov, "primary_candidate_id": primary["candidate_id"],
                                  "split": split, "crop_row_start": r0, "crop_col_start": c0,
                                  "crop_size": CROP_SIZE, "frame_min": lo + 1, "frame_max": hi,
                                  "n_frames": hi - lo, "mean": mean, "std": std,
                                  "normalization_mode": "per_primary_bead_crop_selected_z_stack"})
                for frame in range(lo, hi):
                    checkpoint(cancelled)
                    file_id = next_id[split]
                    next_id[split] += 1
                    image = ((np.asarray(stack[frame, r0:r1, c0:c1], dtype=np.float64) - mean) / std).astype(np.float32)
                    sio.savemat(paths[split] / "clean" / f"im{file_id}.mat", {"I0": image}, do_compression=True)
                    sio.savemat(paths[split] / "noise" / f"im{file_id}.mat", {"g": image}, do_compression=True)
                    count = 0
                    for emitter in emitters:
                        x, y = float(emitter["x"]) - c0, float(emitter["y"]) - r0
                        relative = frame - float(emitter["final_focus_index"])
                        if not 0 <= x < CROP_SIZE or not 0 <= y < CROP_SIZE or abs(relative) > 40:
                            continue
                        z_nm = relative * project.calibration.z_step_nm
                        z = z_nm / project.calibration.pixel_size_nm
                        raw_value = raw_flux[(fov, emitter["candidate_id"])]
                        flux = raw_value * scale
                        labels[split].append([file_id, x, y, z, flux])
                        metadata[split].append({
                            "file_id": file_id, "base_name": fov,
                            "primary_candidate_id": primary["candidate_id"],
                            "emitter_candidate_id": emitter["candidate_id"], "source_frame": frame + 1,
                            "x": x, "y": y, "z": z, "z_nm": z_nm, "flux_sum": flux,
                            "flux_unscaled": raw_value, "crop_row_start": r0, "crop_col_start": c0,
                            "final_focus_frame": float(emitter["final_focus_index"]) + 1,
                            "dataset_split": split})
                        count += 1
                    if not count:
                        raise RuntimeError("An exported sample has no original GT labels.")
                    sample_rows.append({"split": split, "file_id": file_id, "base_name": fov,
                                        "primary_candidate_id": primary["candidate_id"],
                                        "source_frame": frame + 1, "crop_row_start": r0,
                                        "crop_col_start": c0, "n_labels": count})
            del stack
        for split, path in paths.items():
            np.savetxt(path / "label.txt", np.asarray(labels[split]),
                       fmt=["%d", "%.4f", "%.4f", "%.4f", "%.4f"])
            pd.DataFrame(metadata[split]).to_csv(path / "label_metadata.csv", index=False)
        if source_fingerprint != project.fingerprint():
            raise RuntimeError("Source TIFF metadata changed during export. This output is incomplete.")
        pd.DataFrame(sample_rows).to_csv(root / "sample_manifest.csv", index=False)
        pd.DataFrame(norm_rows).to_csv(root / "bead_crop_normalization.csv", index=False)
        pd.DataFrame([{
            "train_fov_count": preview["train"]["fields"], "test_fov_count": preview["test"]["fields"],
            "test_fovs": ";".join(sorted([fov for fov in by_fov if project.manifest["splits"][fov] == "test"], key=natural_key)),
            "accepted_beads": len(accepted), "primary_crop_beads": len(primary_rows),
            "train_samples": next_id["train"] - 1,
            "test_samples": next_id["test"] - 1, "train_label_rows": len(labels["train"]),
            "test_label_rows": len(labels["test"]), "flux_reference_p90": reference,
            "flux_scale": scale, "flux_target_p90": FLUX_TARGET_P90, "crop_size": CROP_SIZE,
            "z_half_range_frames": 40, "z_half_range_nm": 40 * project.calibration.z_step_nm,
            "z_label_units": f"pixels_at_{project.calibration.pixel_size_nm:g}nm"
        }]).to_csv(root / "dataset_summary.csv", index=False)
        result = {"root": str(root), "accepted_beads": len(accepted),
                  "primary_crop_beads": len(primary_rows),
                  "train_samples": next_id["train"] - 1, "test_samples": next_id["test"] - 1,
                  "flux_scale": scale, "calibration": asdict(project.calibration),
                  "clean_noise_identical": True, "stage3_fingerprint": source_fingerprint}
        (root / "export.json").write_text(json.dumps(result, indent=2))
        return result
    except Exception as error:
        (root / "EXPORT_INCOMPLETE.txt").write_text(
            f"{type(error).__name__}: {error}\nDo not use this incomplete output for training.\n")
        raise
