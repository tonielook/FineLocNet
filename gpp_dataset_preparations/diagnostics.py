"""Saved visual evidence for preparation inputs, focus estimation and z correction."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import colormaps, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .algorithms import FINAL_Z_HALF_RANGE_FRAMES
from .calibration import psf_method_label
from .images import DECISION_COLORS, finite, normalized_crop, true_value


STAGES = (
    ("1. Full FOV and rough proposals",
     "Input: source z stacks. Output: full-field projection and candidate regions."),
    ("2. Paired lobes and linked paths",
     "Input: rough proposals. Output: paired-lobe images and per-plane path tables (Algorithm 1 geometry)."),
    ("3. Initial filtering and review",
     "Input: initial focus and lobe metrics. Output: automatic filtering and saved manual decisions."),
    ("4. Consensus empirical PSF",
     "Input: saved accepted initial reviews. Output: consensus PSF, support and held-out validation."),
    ("5. Axial correction",
     "Input: consensus and object stacks. Output: fitted depth, correlation and proposed correction (Algorithm 2 matching)."),
    ("6. Final filtering and review",
     "Input: corrected objects. Output: automatic quality gates and saved final overrides."),
    ("7. Spatial review",
     "Input: saved final middle frames. Output: all-FOV PSF overlay and quick saved decisions."),
    ("8. Dataset output",
     "Input: saved final labels and whole-field splits. Output: train/test MAT crops, labels and provenance."),
)


def _figure(width=10, height=4):
    figure = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(figure)
    return figure


def _save(figure, root, path, stage, label):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    figure.clear()
    return {"stage": stage, "label": label, "path": str(path.relative_to(root))}


def zfit_before_after(entries, z_step_nm, progress=None):
    """Return a paired all-DNA diagnostic and its unmodified saved-curve source data."""
    if not finite(z_step_nm) or z_step_nm <= 0:
        raise ValueError("The acquisition z step must be positive and finite.")
    limit = FINAL_Z_HALF_RANGE_FRAMES * z_step_nm
    palette = [colormaps[name](index) for name in ("tab20", "tab20b", "tab20c") for index in range(20)]
    records, traces, handles = [], [], []
    counts = dict(corrected=0, uncorrected=0, curves_unavailable=0)
    for index, row in enumerate(entries, 1):
        if progress:
            progress(f"Rendering all-FOV z fits {index}/{len(entries)}")
        field, candidate = str(row["base_name"]), int(row["candidate_id"])
        expected = np.asarray(row["expected_z_nm"], dtype=float)
        fitted = np.asarray(row["zfit_curve_nm"], dtype=float)
        shift = row.get("proposed_retained_shift_nm")
        available = (row["stage5_status"] == "ZFIX_COMPUTED"
                     and finite(row.get("proposed_focus_index")) and finite(shift))
        valid_shape = expected.ndim == fitted.ndim == 1 and expected.size and expected.shape == fitted.shape
        drawable = (np.isfinite(expected) & np.isfinite(fitted) & (np.abs(expected) <= limit)
                    if valid_shape else np.asarray([], dtype=bool))
        status = "corrected" if available else "uncorrected"
        reason = "" if available else "No saved retained correction: " + str(row["stage5_status"])
        if not drawable.any():
            status, reason = "curves_unavailable", "Saved curves missing, inconsistent, or without finite samples in range"
        counts[status] += 1
        identity = f"{field} B{candidate:02d}"
        color = palette[(index - 1) % len(palette)]
        linestyle = ("-", "-.", ":")[((index - 1) // len(palette)) % 3] if available else "--"
        suffix = " · no curves" if status == "curves_unavailable" else " · raw" if not available else ""
        handles.append(Line2D([], [], color=color, linestyle=linestyle, label=identity + suffix))
        corrected = fitted - shift if available and valid_shape else np.full(fitted.shape, np.nan)
        for sample in range(expected.size if valid_shape else 1):
            records.append(dict(
                base_name=field, candidate_id=candidate, curve_sample_index=sample if valid_shape else np.nan,
                nominal_z_nm=expected[sample] if valid_shape else np.nan,
                fitted_z_nm=fitted[sample] if valid_shape else np.nan,
                retained_shift_nm=shift if available else np.nan,
                corrected_fitted_z_nm=corrected[sample] if valid_shape else np.nan,
                curve_status=status, reason=reason))
        if drawable.any():
            before = np.where(drawable, fitted, np.nan)
            after = np.where(drawable, corrected, np.nan) if available else before.copy()
            traces.append((identity, color, linestyle, expected, before, after, available))
    handles.append(Line2D([], [], color="black", linestyle="--", label="Nominal z"))
    columns = min(4, len(handles))
    legend_rows = int(np.ceil(len(handles) / columns))
    legend_height = .2 * legend_rows
    height = 5.3 + legend_height
    figure = _figure(12, height)
    figure.set_layout_engine(None)
    left, right = figure.subplots(1, 2, sharex=True, sharey=True)
    figure.subplots_adjust(left=.085, right=.98, bottom=(1 + legend_height) / height,
                           top=1 - .9 / height, wspace=.23)
    for axis, title in zip((left, right), ("a  Before correction", "b  After retained correction")):
        axis.plot([-limit, limit], [-limit, limit], "k--", linewidth=1, label="Nominal z")
        axis.set(xlim=(-limit, limit), ylim=(-limit, limit), title=title,
                 xlabel="Nominal relative z (nm)", ylabel="Fitted z (nm)")
        axis.grid(alpha=.2)
        axis.tick_params(labelsize=9)
    for identity, color, linestyle, expected, before, after, available in traces:
        style = dict(color=color, linestyle=linestyle, linewidth=.9, alpha=.65)
        left.plot(expected, before, label=identity, **style)
        right.plot(expected, after, label=identity if available else identity + " · uncorrected", **style)
    figure.text(.5, 1 - .12 / height, "All ROIs (all FOVs) · z-fit before / after",
                ha="center", va="top", fontsize=13)
    figure.text(.5, 1 - .4 / height,
                f"{len(entries)} DNA · {counts['corrected']} corrected · {counts['uncorrected']} uncorrected · "
                f"{counts['curves_unavailable']} missing/invalid saved curves",
                ha="center", va="top", fontsize=9)
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, (legend_height + .45) / height),
                  ncol=columns, frameon=False, fontsize=8, borderaxespad=0)
    figure.text(.5, .1 / height,
                "Each color/style = one ROI (FOV + DNA ID). Dashed ROI traces remain uncorrected; no correction is assumed.",
                ha="center", fontsize=8.5)
    if not traces:
        for axis in (left, right):
            axis.text(.5, .4, "No drawable saved fits.\nRun stage 5 or inspect its quality flags.",
                      ha="center", transform=axis.transAxes, fontsize=10)
    return figure, pd.DataFrame(records, columns=(
        "base_name", "candidate_id", "curve_sample_index", "nominal_z_nm", "fitted_z_nm",
        "retained_shift_nm", "corrected_fitted_z_nm", "curve_status", "reason"))


def correction_overview(image, entries, field, z_step_nm, progress=None):
    """Display saved matches using the retained shift, never recomputing a fit."""
    figure = _figure(13, 3 + 2.7 * len(entries))
    if not entries:
        figure.text(.5, .5, "No saved corrections for this FOV.\nCheck accepted initial ROIs, or run stage 5.",
                    ha="center")
        return figure
    grid = figure.add_gridspec(len(entries) + 1, 5, height_ratios=[1.3] + [1] * len(entries))
    overview = figure.add_subplot(grid[0, :3])
    if image is not None:
        low, high = np.percentile(image, (1, 99.5))
        overview.imshow(image, cmap="gray", vmin=low, vmax=high)
    summary = figure.add_subplot(grid[0, 3:])
    summary.set_axis_off()
    decisions = [row.get("report_decision", "needs_review") for row in entries]
    names = {"accept": "ACCEPTED", "reject": "REJECTED", "needs_review": "PENDING"}
    lines = [f"{field} · {len(entries)} DNA",
             f"{decisions.count('accept')} accepted · {decisions.count('reject')} rejected · "
             f"{decisions.count('needs_review')} pending",
             "Green: accepted · Red: rejected · Amber: pending",
             "Decisions from saved stage 6; frames remain stage-5 proposals.",
             "Frames: −10 / proposed middle / +10", "After correction = fitted depth − retained shift",
             "Residual = corrected fitted depth − nominal depth", "Blue right-hand axis: matching correlation", ""]
    for index, row in enumerate(entries, 1):
        if progress:
            progress(f"Rendering correction report {index}/{len(entries)}")
        identity = f"B{int(row['candidate_id']):02d}"
        computed = row["stage5_status"] == "ZFIX_COMPUTED"
        decision = row.get("report_decision", "needs_review")
        source = row.get("report_decision_source", "run stage 6")
        source = "manual" if source == "human" else source
        disposition = f"{names[decision]} · {source}"
        color = DECISION_COLORS[decision]
        overview.add_patch(Rectangle((row["x"] - 30, row["y"] - 30), 60, 60,
                                     fill=False, edgecolor=color))
        overview.text(row["x"] + 31, row["y"], identity + " " + names[decision], color=color, fontsize=8)
        focus, shift = row.get("proposed_focus_index"), row.get("proposed_retained_shift_nm")
        available = computed and finite(focus) and finite(shift)
        description = (f"middle f{focus + 1:.2f} · shift {shift:+.0f} nm" if available
                       else "matching unavailable · initial middle shown")
        lines.append(f"{identity}: {disposition}")
        for column, (crop, frame, offset, x, y) in enumerate(row["frames"]):
            axis = figure.add_subplot(grid[index, column])
            axis.imshow(crop, cmap="gray", vmin=0, vmax=1)
            axis.plot(x, y, "+", color=color, markersize=6)
            title = f"f{frame + 1} · {offset:+d}"
            if offset == 0:
                title = identity + " · " + disposition + "\n" + description + f"\nshown frame f{frame + 1}"
            axis.set_title(title, fontsize=7.5, color=color if offset == 0 else "black")
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_color(color if offset == 0 else "white")
                spine.set_linewidth(2 if offset == 0 else .5)
        fit_axis = figure.add_subplot(grid[index, 3])
        residual_axis = figure.add_subplot(grid[index, 4])
        expected = np.asarray(row["expected_z_nm"], dtype=float)
        fitted = np.asarray(row["zfit_curve_nm"], dtype=float)
        if (available and expected.size and expected.shape == fitted.shape
                and np.any(np.isfinite(expected) & np.isfinite(fitted))):
            corrected = fitted - shift
            finite_points = np.isfinite(expected) & np.isfinite(fitted) & (np.abs(expected) <= 2000)
            used = np.asarray(row["zfit_used_mask"], dtype=bool)
            local = np.asarray(row["zfit_local_mask"], dtype=bool)
            used = finite_points & used if used.shape == expected.shape else finite_points
            local = finite_points & local if local.shape == expected.shape else np.zeros(expected.shape, dtype=bool)
            fit_axis.plot(expected[finite_points], fitted[finite_points], ".", alpha=.25,
                          color="#777777", label="Before correction")
            fit_axis.plot(expected[used], corrected[used], ".-", color="#0072B2",
                          markersize=2, label="After retained shift")
            fit_axis.plot(expected[local], corrected[local], ".", color="#D55E00", label="Local matches")
            fit_axis.plot([-2000, 2000], [-2000, 2000], "k--", linewidth=.7, label="Ideal")
            fit_axis.legend(fontsize=6, loc="upper left")
            residual_axis.plot(expected[used], (corrected - expected)[used], ".-",
                               color="#777777", markersize=2, alpha=.5, label="Residual")
            residual_axis.plot(expected[local], (corrected - expected)[local], ".-",
                               color="#8b2e2e", markersize=3, label="Local residual")
            residual_axis.axhline(0, color="black", linewidth=.7)
            correlation = np.asarray(row["zfit_correlation_curve"], dtype=float)
            if correlation.shape == expected.shape:
                corr_axis = residual_axis.twinx()
                corr_axis.plot(expected[finite_points], correlation[finite_points],
                               color="#0072B2", alpha=.7, label="Matching correlation")
                corr_axis.set(ylim=(-.05, 1.05), ylabel="Correlation")
                corr_axis.tick_params(labelsize=7)
                corr_axis.yaxis.label.set_size(7)
            for axis in (fit_axis, residual_axis):
                axis.axvspan(-20 * z_step_nm, 20 * z_step_nm, color="#e69f00", alpha=.07)
        else:
            reason = str(row.get("zfit_failure_reasons", ""))
            message = "Matching unavailable" if not available else "Saved fit curves unavailable"
            for axis in (fit_axis, residual_axis):
                axis.text(.5, .5, message + ("\n" + reason if reason and reason != "nan" else ""),
                          ha="center", va="center", transform=axis.transAxes, fontsize=8, wrap=True)
        fit_axis.set(title="Before / after z fit", xlabel="Nominal z (nm)", ylabel="Fitted z (nm)",
                     xlim=(-2000, 2000), ylim=(-2000, 2000))
        residual_axis.set(title="Residual / correlation", xlabel="Nominal z (nm)",
                          ylabel="Residual (nm)", xlim=(-2000, 2000))
        for axis in (fit_axis, residual_axis):
            axis.tick_params(labelsize=7)
            axis.title.set_size(8)
            axis.xaxis.label.set_size(7)
            axis.yaxis.label.set_size(7)
            axis.grid(alpha=.2)
    overview.set(title="Input: FOV and initial ROI positions")
    overview.set_axis_off()
    summary.text(0, 1, "\n".join(lines), va="top", fontsize=8, transform=summary.transAxes)
    figure.suptitle(f"{field} · per-FOV z-correction report", fontsize=12)
    return figure


def field_evidence(root, index, field, projection, candidates, *, flat=False):
    folder = (root if flat else root / "01_roi_detection") / f"field_{index:03d}"
    entries = []
    low, high = np.percentile(projection, (1, 99.5))
    for marked in (False, True):
        figure = _figure(8, 6)
        axis = figure.add_subplot()
        axis.imshow(projection, cmap="gray", vmin=low, vmax=high)
        axis.set_title(f"{field} | all-z top-k projection"
                       + (" | rough proposals" if marked else " | full FOV input"))
        if marked:
            for row in candidates:
                color = "#0072B2" if row.get("stage1_passed", True) else "#D55E00"
                axis.add_patch(Rectangle((row["x"] - 30, row["y"] - 30), 60, 60,
                                         fill=False, edgecolor=color))
                axis.text(row["x"] + 31, row["y"], f"B{row['candidate_id']:02d}",
                          color=color, fontsize=8)
        axis.set(xlabel="x (source pixels)", ylabel="y (source pixels)")
        name = "rough_proposals" if marked else "full_fov"
        entries.append(_save(figure, root, folder / f"{name}.png", 1,
                             f"{field} | {'Rough proposals' if marked else 'Full FOV'}"))
        entries[-1].update(field=field, role="output" if marked else "input")
    return entries


def candidate_evidence(root, index, stack, row, track, estimate, *, flat=False):
    identity = f"{row['base_name']} B{row['candidate_id']:02d}"
    folder = (root if flat else root / "02_lobe_symmetry") / f"field_{index:03d}"
    stem = f"B{row['candidate_id']:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(track, columns=list(track[0]) if track else
                 ["frame", "length", "strength", "balance"]).to_csv(
                     folder / f"{stem}_linked_pairs.csv", index=False)
    focus = row["initial_focus_index"]
    center = int(np.clip(round(focus), 0, len(stack) - 1)) if finite(focus) else len(stack) // 2
    proposal = dict(row, x=row.get("x_stage1", row["x"]), y=row.get("y_stage1", row["y"]))
    r0 = max(0, round(proposal["y"]) - 30)
    c0 = max(0, round(proposal["x"]) - 30)
    figure = _figure()
    for panel, offset in enumerate((-5, 0, 5), 1):
        frame = int(np.clip(center + offset, 0, len(stack) - 1))
        axis = figure.add_subplot(1, 3, panel)
        crop, _, _ = normalized_crop(stack[frame], proposal, crop_half=30)
        axis.imshow(crop, cmap="gray", vmin=0, vmax=1)
        pair = next((pair for pair in track if pair["frame"] == frame), None)
        if pair is not None:
            axis.plot([pair["lobe1_x"], pair["lobe2_x"]],
                      [pair["lobe1_y"], pair["lobe2_y"]], "o-", color="#E69F00")
        axis.plot(row["x"] - c0, row["y"] - r0, "+", color="#56B4E9")
        middle = "proposed middle" if finite(focus) else "acquisition middle; focus unavailable"
        axis.set_title(f"Plane {frame + 1}" + (f" | {middle}" if offset == 0 else "")
                       + ("\nNo linked pair" if pair is None else ""), fontsize=10)
        axis.set_axis_off()
    figure.suptitle(identity + " | paired lobes and refined midpoint")
    entries = [_save(figure, root, folder / f"{stem}_pairing.png", 2, identity + " | paired lobes")]
    figure = _figure()
    for panel, (key, smooth, title) in enumerate((
            ("length", "smoothed_lengths", "Lobe separation (pixels)"),
            ("strength", "smoothed_log_strengths", "Log pair strength (LoG response)")), 1):
        axis = figure.add_subplot(1, 2, panel)
        if track:
            frames = np.asarray([pair["frame"] + 1 for pair in track])
            values = np.asarray([pair[key] for pair in track])
            if key == "strength":
                values = np.log(np.maximum(values, 1e-12))
            axis.plot(frames, values, ".", color="#777777", label="Linked observations")
            if estimate.get("curve_frames"):
                axis.plot(np.asarray(estimate["curve_frames"]) + 1, estimate[smooth],
                          color="#E69F00", label="Smoothed curve")
            if finite(focus):
                axis.axvline(focus + 1, color="#0072B2", label="Proposed focus")
            axis.legend(fontsize=8)
        else:
            axis.text(.5, .5, "No linked lobe path\nReview is required", ha="center",
                      va="center", transform=axis.transAxes)
        axis.set(xlabel="Source plane (1-based)", ylabel=title)
    figure.suptitle(identity + " | initial focus evidence (strength is not calibrated photon flux)")
    entries.append(_save(figure, root, folder / f"{stem}_focus.png", 3, identity + " | separation / strength"))
    for entry, role in zip(entries, ("pairing", "focus")):
        entry.update(field=row["base_name"], candidate_id=int(row["candidate_id"]), role=role)
    return entries


def psf_display_interval(spline):
    z_axis = np.asarray(spline["z_axis_nm"])
    if "aggregation" in spline:
        return z_axis, np.arange(len(z_axis)), (float(z_axis[0]), float(z_axis[-1]))
    return z_axis, np.flatnonzero(np.abs(z_axis) <= 2000), (-2000, 2000)


def depth_agreement_axis(axis, profiles, threshold, selected=None, depth_nm=0.):
    axis.set(title="Shape agreement at each depth", xlabel="Relative z (nm)",
             ylabel="Minimum peer correlation", ylim=(-1.05, 1.05))
    if profiles.empty:
        axis.text(.5, .5, "No saved depth-agreement curves.\nInspect selection reasons or rerun stage 4.",
                  ha="center", va="center", transform=axis.transAxes, fontsize=9)
        return
    labels = set()
    for (field, candidate), group in profiles.groupby(["base_name", "candidate_id"], sort=False):
        chosen = (str(field), int(candidate)) == selected
        inlier = group["consensus_inlier"].map(true_value).all()
        label = f"{field} B{int(candidate):02d}" if chosen else "Inliers" if inlier else "Outliers"
        color = "#0072B2" if chosen else "#238866" if inlier else "#b34c43"
        axis.plot(group["z_nm"], group["minimum_peer_correlation"], color=color,
                  linewidth=1.8 if chosen else .7, alpha=1 if chosen else .4,
                  label=label if label not in labels else "_nolegend_")
        labels.add(label)
    axis.axhline(threshold, color="black", linestyle="--", linewidth=.8, label="Required")
    axis.axvline(0, color="#888888", linestyle=":", linewidth=.7)
    if depth_nm:
        axis.axvline(depth_nm, color="#0072B2", linewidth=.8)
    axis.grid(alpha=.15)
    axis.legend(fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.32),
                ncol=3, frameon=False, borderaxespad=0)
    axis.tick_params(labelsize=8)
    axis.title.set_fontsize(10)
    axis.xaxis.label.set_fontsize(9)
    axis.yaxis.label.set_fontsize(9)


def calibration_evidence(root, run, consensus, fits, final, stages=(4, 5, 6), *, flat=False, z_step_nm=50.):
    entries = []
    psf_folder = run if flat else run / "04_consensus_psf"
    fit_folder = run if flat else run / "05_psf_zfix"
    final_folder = run if flat else run / "06_final_labels"
    spline = consensus.get("spline")
    if 4 in stages and spline is not None:
        volume = np.asarray(spline["psf_volume"])
        z_axis, usable, limits = psf_display_interval(spline)
        indices = usable[np.rint(np.linspace(0, len(usable) - 1, 5)).astype(int)]
        method = psf_method_label(spline.get("aggregation", "historical median"))
        figure = _figure(12, 3)
        for panel, index in enumerate(indices, 1):
            axis = figure.add_subplot(1, 5, panel)
            axis.imshow(volume[index], cmap="gray", vmin=0, vmax=float(volume.max()))
            axis.set_title(f"{z_axis[index]:g} nm", fontsize=10)
            axis.set_axis_off()
        figure.suptitle(f"Empirical PSF | {method} | {consensus['validation']['status']}")
        entries.append(_save(figure, root, psf_folder / "consensus_preview.png",
                             4, "Consensus PSF | depth slices"))
        if "support_counts" in spline:
            figure = _figure(8, 3)
            axis = figure.add_subplot()
            axis.plot(z_axis, spline["support_counts"], ".-", color="#0072B2")
            axis.set(xlabel="Depth from aligned middle (nm)", ylabel="Contributing ROIs (count)",
                     title=f"Empirical PSF support | {method}", xlim=limits, ylim=(0, None))
            entries.append(_save(figure, root, psf_folder / "support_preview.png",
                                 4, "Consensus PSF | plane support"))
    elif 4 in stages:
        figure = _figure(8, 3)
        axis = figure.add_subplot()
        axis.text(.5, .5, f"Consensus unavailable\n{consensus['validation']['status']}",
                  ha="center", va="center", transform=axis.transAxes)
        axis.set_axis_off()
        entries.append(_save(figure, root, psf_folder / "consensus_preview.png",
                             4, "Consensus failed | inspect validation tables"))
    if 4 in stages and (psf_folder / "04_depth_agreement.csv").is_file():
        figure = _figure(9, 3.8)
        depth_agreement_axis(
            figure.add_subplot(), pd.read_csv(psf_folder / "04_depth_agreement.csv"),
            consensus["validation"]["per_depth_correlation_minimum"])
        with rc_context({"pdf.fonttype": 42}):
            figure.savefig(psf_folder / "depth_agreement_preview.pdf")
        entries.append(_save(figure, root, psf_folder / "depth_agreement_preview.png",
                             4, "Shape agreement | every depth and middle"))
    final_by_key = {(row["base_name"], int(row["candidate_id"])): row for row in final}
    if 5 in stages:
        overview_rows = []
        for row in fits:
            corrected = final_by_key[(row["base_name"], int(row["candidate_id"]))]
            overview_rows.append(dict(
                row, proposed_retained_shift_nm=row.get(
                    "proposed_retained_shift_nm", corrected.get("zfit_applied_shift_nm")),
                proposed_focus_index=row.get("proposed_focus_index", corrected.get("final_focus_index"))))
        figure, curves = zfit_before_after(overview_rows, z_step_nm)
        fit_folder.mkdir(parents=True, exist_ok=True)
        curves.to_csv(fit_folder / "05_zfit_before_after_curves.csv", index=False)
        with rc_context({"pdf.fonttype": 42}):
            figure.savefig(fit_folder / "05_zfit_before_after.pdf")
        entries.append(_save(figure, root, fit_folder / "05_zfit_before_after.png",
                             5, "All FOVs | z-fit before / after"))
        entries[-1]["role"] = "overview"
    for index, row in enumerate(fits, 1):
        if 5 not in stages:
            break
        identity = f"{row['base_name']} B{row['candidate_id']:02d}"
        corrected = final_by_key[(row["base_name"], int(row["candidate_id"]))]
        expected = np.asarray(row["expected_z_nm"])
        fitted = np.asarray(row["zfit_curve_nm"])
        corr = np.asarray(row["zfit_correlation_curve"])
        figure = _figure()
        left, right = figure.subplots(1, 2)
        if len(expected) and len(fitted) == len(expected):
            shift = float(corrected.get("zfit_applied_shift_nm", 0))
            left.plot(expected, expected, color="black", label="Nominal depth")
            left.plot(expected, fitted, color="#777777", label="Before correction")
            left.plot(expected, fitted - shift, color="#0072B2", label="Fitted z minus retained shift")
            left.legend(fontsize=8)
            if len(corr) == len(expected):
                right.plot(expected, corr, color="#0072B2")
            else:
                right.text(.5, .5, "No correlation curve", ha="center", transform=right.transAxes)
            columns = {"expected_z_nm": expected, "fitted_z_nm": fitted,
                       "fitted_minus_retained_shift_nm": fitted - shift,
                       "label_z_after_focus_shift_nm": expected + shift}
            for name in ("zfit_correlation_curve", "zfit_used_mask", "zfit_local_mask"):
                values = np.asarray(row[name])
                if len(values) == len(expected):
                    columns[name] = values
            pd.DataFrame(columns).to_csv(
                fit_folder / f"object_{index:04d}_curves.csv", index=False)
        else:
            for axis in (left, right):
                axis.text(.5, .5, "Fit not available\nInspect quality flags", ha="center",
                          va="center", transform=axis.transAxes)
        left.set(xlabel="Nominal z (nm)", ylabel="Fitted z (nm)")
        right.set(xlabel="Nominal z (nm)", ylabel="Matching correlation")
        figure.suptitle(identity + " | " + str(corrected.get("final_decision", row["stage5_status"])))
        entries.append(_save(figure, root, fit_folder / f"object_{index:04d}_zfix.png",
                             5, identity + " | axial correction"))
        entries[-1].update(field=row["base_name"], candidate_id=int(row["candidate_id"]), role="fit")
    if 6 not in stages:
        return entries
    figure = _figure()
    axis = figure.add_subplot()
    names = [f"{row['base_name']} B{row['candidate_id']:02d}" for row in final]
    initial = [row["initial_focus_index"] + 1 for row in final]
    corrected = [row["final_focus_index"] + 1 for row in final]
    axis.plot(np.arange(len(names)), initial, ".", color="#777777", label="Initial focus")
    axis.plot(np.arange(len(names)), corrected, ".", color="#0072B2", label="Final focus")
    tick_indices = np.arange(0, len(names), max(1, int(np.ceil(len(names) / 20))))
    axis.set_xticks(tick_indices, [names[index] for index in tick_indices],
                    rotation=45, ha="right", fontsize=8)
    if len(names) > 20:
        axis.set_xlabel("All candidates plotted; selected identity labels shown")
    axis.set_ylabel("Source focus plane (1-based)")
    axis.set_title("Automatic final labels | optional human review; quality gates determine export eligibility")
    axis.legend(fontsize=8)
    entries.append(_save(figure, root, final_folder / "focus_summary.png",
                         6, "Final focus summary | automatic baseline"))
    return entries
