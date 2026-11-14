"""Read TIFFs and stage artifacts off the GUI thread; return arrays, never Qt widgets."""

import copy
from collections import OrderedDict
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from . import diagnostics, stages
from .calibration import psf_method_label
from .images import FRAME_OFFSETS, TiffPageCache, center_thumbnail_crop, finite, normalized_crop, true_value
from .pipeline import checkpoint


def snapshot(project):
    result = copy.copy(project)
    result.manifest = copy.deepcopy(project.manifest)
    result.stage3, result.final = project.stage3.copy(), project.final.copy()
    return result


class ViewReader:
    def __init__(self):
        self.thumbnails = OrderedDict()
        self.tables = {}

    def read(self, project, stage, source, selected, all_fields, focus, progress, cancelled, *,
             decision="all", correction_scope="field", psf_filter="all"):
        checkpoint(cancelled)
        if correction_scope not in ("overview", "field"):
            raise ValueError(f"Unknown correction report scope: {correction_scope}")
        if psf_filter not in ("all", "inlier", "outlier", "ineligible"):
            raise ValueError(f"Unknown PSF candidate filter: {psf_filter}")
        identity = (str(project.root), project.manifest["revision"],
                    tuple((key, value.get("path")) for key, value in project.manifest.get("stages", {}).items()))
        table_key = (identity, stage)
        if table_key not in self.tables:
            requested = 3 if stage == 4 else stage
            self.tables[table_key] = stages.table(project, requested)
        rows = self.tables[table_key].copy()
        if stage == 4 and not rows.empty:
            rows = rows[rows["effective_decision"] == "accept"]
        if stage == 7:
            if decision not in ("all", "accept", "reject"):
                raise ValueError(f"Unknown spatial decision filter: {decision}")
            if decision != "all" and not rows.empty:
                mask = rows["effective_decision"].eq(decision)
                if decision == "accept":
                    mask &= rows["has_final_review"].map(true_value)
                rows = rows[mask]
        field = stages.field_name(source) if source else None
        inventory = project.stage3 if not project.stage3.empty else rows
        if source and not inventory.empty and "tif_path" in inventory:
            target = source.resolve()
            matching = [path for path in inventory["tif_path"].astype(str).unique()
                        if Path(path).resolve() == target]
            found = inventory.loc[inventory["tif_path"].astype(str).isin(matching), "base_name"]
            if not found.empty:
                field = str(found.iloc[0])
        subset = rows[rows["base_name"] == field] if field and not rows.empty else rows
        visible = rows if stage == 7 and all_fields else subset
        selection = visible if stage == 7 else subset
        key = selected
        if not selection.empty:
            if key is None or not ((selection["base_name"] == key[0]) & (selection["candidate_id"] == key[1])).any():
                key = (str(selection.iloc[0]["base_name"]), int(selection.iloc[0]["candidate_id"]))
        else:
            key = None
        selected_rows = selection[(selection["base_name"] == key[0]) &
                                  (selection["candidate_id"] == key[1])] if key else pd.DataFrame()
        row = selected_rows.iloc[0].to_dict() if not selected_rows.empty else None
        if stage == 7 and row:
            field = str(row["base_name"])
            subset = rows[rows["base_name"] == field]
        result = dict(stage=stage, rows=rows, subset=subset, field=field, key=key, row=row,
                      image=None, strip=[], gallery=[], overlay=[], psf=None,
                      entries=[], details=[], source=source, visible=visible,
                      corrections=[], correction_png=None, correction_scope=correction_scope,
                      gallery_info={}, agreement=pd.DataFrame())
        cache = TiffPageCache(max_pages=12, max_files=2)
        try:
            def thumbnail(candidate, index):
                checkpoint(cancelled)
                path = candidate["tif_path"]
                norm = tuple(candidate.get(name) for name in (
                    "review_norm_median", "review_norm_scale", "review_norm_display_low_z",
                    "review_norm_display_high_z"))
                item_key = (identity, path, candidate["x"], candidate["y"], index, norm)
                if item_key not in self.thumbnails:
                    lower, upper = int(np.floor(index)), int(np.ceil(index))
                    plane = cache.frame(path, lower)
                    if upper != lower:
                        fraction = index - lower
                        plane = (1 - fraction) * plane.astype(float) + fraction * cache.frame(path, upper)
                    crop, x, y = normalized_crop(plane, candidate)
                    self.thumbnails[item_key] = center_thumbnail_crop(crop, x, y)
                    while len(self.thumbnails) > 512:
                        self.thumbnails.popitem(last=False)
                self.thumbnails.move_to_end(item_key)
                return self.thumbnails[item_key]

            if source and (stage in (1, 3, 6) or stage == 5 and correction_scope == "field"):
                progress("Loading selected FOV…")
                index = int(np.clip(round(focus), 0, cache.frame_count(source) - 1)) if finite(focus) else (
                    int(np.clip(round(row.get("display_focus_index", row.get("initial_focus_index", 0))),
                                0, cache.frame_count(source) - 1)) if row else cache.frame_count(source) // 2)
                saved = stages.directory(project, 1) / (
                    f"projection_{list(project.source_paths).index(source) + 1:03d}.npy") if stage == 1 and stages.record(project, 1) else None
                result["image"] = np.load(saved, allow_pickle=False) if saved and saved.is_file() else cache.frame(source, index).copy()
                result["image_title"] = f"{field} · " + ("all-z projection" if saved and saved.is_file() else f"source plane {index + 1}")
            if row and stage in (2, 3, 6, 7):
                center = focus if finite(focus) else row.get("display_focus_index", row.get("initial_focus_index"))
                center = float(center) if finite(center) else (row["num_frames"] - 1) / 2
                offsets = (-5, 0, 5) if stage == 2 else FRAME_OFFSETS
                for offset in offsets:
                    checkpoint(cancelled)
                    index = int(np.clip(round(center + offset), 0, row["num_frames"] - 1))
                    crop, x, y = normalized_crop(cache.frame(row["tif_path"], index), row, crop_half=30)
                    result["strip"].append((crop, f"{offset:+d}\nf{index + 1}", offset == 0, x, y))
            if stage == 4:
                candidates = stages.table(project, 4)
                if stages.record(project, 4):
                    result["psf"] = stages.load_consensus(project)
                    profile_path = stages.directory(project, 4) / "04_depth_agreement.csv"
                    if profile_path.is_file():
                        result["agreement"] = pd.read_csv(profile_path)
                saved_by_key = {(str(row["base_name"]), int(row["candidate_id"])): row
                                for row in candidates.to_dict("records")}
                saved_settings = (stages.record(project, 4) or {}).get("settings", {})
                half = int(saved_settings.get("half_window_frames", stages.options(project, 4)["half_window_frames"]))
                offset = int(np.clip(focus if finite(focus) else 0, -half, half))
                result.update(depth_half_window=half, depth_offset=offset)
                counts = dict(inlier=0, outlier=0, ineligible=0, pending=0)
                pool = rows.to_dict("records")
                for index, candidate in enumerate(pool, 1):
                    checkpoint(cancelled)
                    identity_key = (str(candidate["base_name"]), int(candidate["candidate_id"]))
                    saved = saved_by_key.get(identity_key)
                    if saved:
                        state = saved.get("selection_status")
                        if not isinstance(state, str):
                            state = "inlier" if true_value(saved["consensus_inlier"]) else "outlier"
                        reason = str(saved.get("selection_reason", "Historical selection; rerun stage 4 for depth-level reasons."))
                    else:
                        state = "ineligible" if stages.record(project, 4) else "pending"
                        reason = ("Historical result did not record this input's exclusion reason; rerun stage 4."
                                  if stages.record(project, 4) else "Run stage 4 to classify this input.")
                    counts[state] += 1
                    info = dict(saved or {}, state=state, reason=reason)
                    result["gallery_info"][identity_key] = info
                    if psf_filter != "all" and state != psf_filter:
                        continue
                    center = candidate.get("display_focus_index", candidate.get("initial_focus_index"))
                    position = center + offset if finite(center) else np.nan
                    available = finite(position) and 0 <= np.floor(position) <= np.ceil(position) < candidate["num_frames"]
                    tile = thumbnail(candidate, position) if available else None
                    labels = {"inlier": "Inlier", "outlier": "Outlier", "ineligible": "Excluded", "pending": "Not processed"}
                    label = labels[state] + (" · Typical ROI" if saved and true_value(saved.get("consensus_medoid")) else "")
                    scores = ""
                    if saved and finite(saved.get("middle_correlation")) and finite(saved.get("minimum_depth_correlation")):
                        scores = f"\nmid {saved['middle_correlation']:.2f} · low {saved['minimum_depth_correlation']:.2f}"
                    if not available:
                        scores = "\nNo acquired plane here"
                    result["gallery"].append((tile, f"{identity_key[0]} B{identity_key[1]:02d}\n{label}{scores}", identity_key))
                    progress(f"Loading PSF inputs at {offset:+d} frames · {index}/{len(pool)}")
                keys = [entry[2] for entry in result["gallery"]]
                if result["key"] not in keys:
                    result["key"] = keys[0] if keys else None
                    selected_rows = rows[(rows["base_name"] == keys[0][0]) &
                                         (rows["candidate_id"] == keys[0][1])] if keys else pd.DataFrame()
                    result["row"] = selected_rows.iloc[0].to_dict() if not selected_rows.empty else None
                    if result["row"]:
                        result["field"] = result["row"]["base_name"]
                        result["subset"] = rows[rows["base_name"] == result["field"]]
                spline = (result.get("psf") or {}).get("spline") or {}
                method = psf_method_label(spline.get("aggregation", "historical median")) if spline else "unavailable"
                result["gallery_counts"] = counts
                result["details"].append(
                    f"{len(pool)} inputs · {counts['inlier']} inliers · {counts['outlier']} outliers · "
                    f"{counts['ineligible']} excluded · {counts['pending']} not processed. "
                    f"Showing {len(keys)} at {offset:+d} frames ({offset * project.calibration.z_step_nm:+g} nm). "
                    f"Saved reference: {method}. Inlier membership is not a final acceptance decision.")
                selected_info = result["gallery_info"].get(result["key"])
                if selected_info:
                    result["details"].append("Selected input: " + selected_info["reason"])
            if stage == 5:
                result["statuses"] = stages.statuses(project)
                final_current = result["statuses"][6] == "Complete"
                final_rows = project.rows("final") if final_current else pd.DataFrame()
                final_by_key = {
                    (str(row["base_name"]), int(row["candidate_id"])): row
                    for row in final_rows.to_dict("records") if true_value(row["has_final_review"])}
                report_rows = rows if correction_scope == "overview" else subset
                fits = stages.load_fits(
                    project, field=None if correction_scope == "overview" else field) if not report_rows.empty else []
                for index, candidate in enumerate(fits, 1):
                    checkpoint(cancelled)
                    saved = final_by_key.get((str(candidate["base_name"]), int(candidate["candidate_id"])))
                    candidate["report_decision"] = saved["effective_decision"] if saved else "needs_review"
                    candidate["report_decision_source"] = (
                        saved["decision_source"] if saved else
                        "no saved final decision" if final_current else
                        "run stage 6" if result["statuses"][6] == "Not run" else "rerun stage 6")
                    center = candidate.get("proposed_focus_index")
                    corrected = finite(center)
                    center = center if corrected else candidate["initial_focus_index"]
                    center = center if finite(center) else (candidate["num_frames"] - 1) / 2
                    frames = []
                    for offset in (() if correction_scope == "overview" else (-10, 0, 10)):
                        checkpoint(cancelled)
                        frame = int(np.clip(round(center + offset), 0, candidate["num_frames"] - 1))
                        crop, x, y = normalized_crop(cache.frame(candidate["tif_path"], frame),
                                                     candidate, crop_half=30)
                        frames.append((crop, frame, offset, x, y))
                    result["corrections"].append(dict(candidate, frames=frames))
                    progress(f"Loading correction diagnostics {index}/{len(fits)}")
                def rendering_progress(text):
                    checkpoint(cancelled)
                    progress(text)
                if correction_scope == "overview":
                    figure, curves = diagnostics.zfit_before_after(
                        result["corrections"], project.calibration.z_step_nm, rendering_progress)
                    missing = int(curves.drop_duplicates(["base_name", "candidate_id"])["curve_status"]
                                  .eq("curves_unavailable").sum())
                    result["details"].append(
                        f"All-FOV before/after overview · {missing} DNA without drawable saved curves. "
                        "Click a TIFF for its image report; use the view selector to return to the overview.")
                else:
                    figure = diagnostics.correction_overview(
                        result["image"], result["corrections"], field,
                        project.calibration.z_step_nm, rendering_progress)
                try:
                    with BytesIO() as output:
                        figure.savefig(output, format="png", dpi=120)
                        result["correction_png"] = output.getvalue()
                finally:
                    figure.clear()
                computed = int(report_rows["stage5_status"].eq("ZFIX_COMPUTED").sum()) if not report_rows.empty else 0
                name = "All FOVs" if correction_scope == "overview" else field
                result["details"].append(
                    f"{name}: {len(report_rows)} DNA · {computed} corrections computed · "
                    f"{len(report_rows) - computed} unavailable. Final acceptance is decided in stage 6.")
                decisions = [row["report_decision"] for row in result["corrections"]]
                result["details"].append(
                    f"Stage-6 decisions: {decisions.count('accept')} accepted · "
                    f"{decisions.count('reject')} rejected · {decisions.count('needs_review')} pending."
                    + ("" if final_current else " Run/rerun stage 6 for current final decisions."))
            if stage == 7:
                for index, candidate in enumerate(visible.to_dict("records"), 1):
                    center = int(np.clip(round(candidate["display_focus_index"]), 0, candidate["num_frames"] - 1))
                    result["overlay"].append((candidate, thumbnail(candidate, center)))
                    progress(f"Loading spatial PSFs {index}/{len(visible)}")
                name = {"all": "all", "accept": "accepted", "reject": "rejected"}[decision]
                result["details"].append(
                    f"{len(visible)} {name} DNA shown. The filter applies to the overlay, DNA lists and frame selection.")
            if stage in (1, 2):
                entries = stages.previews(project, stage)
                result["entries"] = [dict(entry, absolute=str(project.root / entry["path"]))
                                     for entry in entries if entry.get("field") == field and (
                                         stage == 1 and entry.get("role") == "output" or
                                         stage == 2 and key and entry.get("candidate_id") == key[1])]
                for entry in result["entries"]:
                    checkpoint(cancelled)
                    entry["image_bytes"] = Path(entry["absolute"]).read_bytes()
            checkpoint(cancelled)
            return result
        finally:
            cache.close()
