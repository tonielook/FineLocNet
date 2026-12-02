"""Offline, self-contained reports linking selected object labels to their results."""

import base64
import io
import json
import os
import pickle
import subprocess
import sys
import tempfile
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from ._widgets import EnsembleMSDWidget, bead_color

from .modality import normalize_preview_channel, preview_channel_limits


FIT_COLUMNS = [
    "motion_type",
    "axis",
    "alpha_mode",
    "alpha",
    "Dstar_nm",
    "r2",
    "fit_tau_start_s",
    "fit_tau_end_s",
    "fit_n_points",
    "n_beads_total",
    "n_videos_total",
]
AVERAGE_COLUMNS = [
    "motion_type",
    "axis",
    "lag_frame",
    "tau_s",
    "MSD_mean_nm2",
    "MSD_std_nm2",
    "MSD_sem_nm2",
    "n_beads",
    "n_videos",
    "n_displacement_pairs",
]
TABLE_LABELS = {
    "motion_type": "Motion",
    "axis": "Axis",
    "alpha_mode": "Alpha mode",
    "alpha": "Alpha",
    "Dstar_nm": "D* (nm^2/s^alpha)",
    "r2": "R^2 (log space)",
    "fit_tau_start_s": "Fit start (s)",
    "fit_tau_end_s": "Fit end (s)",
    "fit_n_points": "Fit lag points",
    "n_beads_total": "Object tracks",
    "n_beads": "Object contributors",
    "n_videos": "Videos",
    "n_videos_total": "Videos",
    "n_displacement_pairs": "Displacement pairs",
    "lag_frame": "Lag (frames)",
    "tau_s": "Tau (s)",
    "MSD_mean_nm2": "Mean MSD (nm^2)",
    "MSD_std_nm2": "SD (nm^2)",
    "MSD_sem_nm2": "SEM (nm^2)",
    "dna_id": "Object ID",
    "included_DNA_IDs": "Included object IDs",
    "included_DNA_count": "Included object count",
    "frame": "Frame (1-based)",
    "time_s": "Time (s)",
    "registration_valid": "Registration QC valid",
    "registration_missing": "Cell transform unavailable",
}


def summarize_msd(
    records: pd.DataFrame, fit_fraction: float
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Use the ensemble page's estimators, weighting, and fit-window rules."""
    averages = []
    fits = []
    if records.empty:
        return (
            pd.DataFrame(columns=AVERAGE_COLUMNS),
            pd.DataFrame(columns=FIT_COLUMNS),
        )
    for motion, group in records.groupby("motion_type"):
        curves = {
            axis: EnsembleMSDWidget._average_curve(group[group["axis"] == axis])
            for axis in EnsembleMSDWidget.AXES
        }
        mode, alpha = EnsembleMSDWidget._resolve_group_alpha_settings(group)
        if mode == "auto":
            alpha = EnsembleMSDWidget._estimate_shared_alpha(curves, fit_fraction)
        for axis, curve in curves.items():
            subset = group[group["axis"] == axis]
            for _, point in curve.iterrows():
                row = point.to_dict()
                row.update(
                    {
                        "motion_type": motion,
                        "axis": axis,
                        "MSD_sem_nm2": (
                            float(point["MSD_std_nm2"])
                            / np.sqrt(float(point["n_beads"]))
                        ),
                    }
                )
                averages.append(row)
            fit = EnsembleMSDWidget._fit_average_curve(curve, alpha, fit_fraction, mode)
            if fit is not None:
                fits.append(
                    dict(
                        fit,
                        motion_type=motion,
                        axis=axis,
                        n_beads_total=int(subset["bead_key"].nunique()),
                        n_videos_total=int(subset["video"].nunique()),
                    )
                )
    return (
        pd.DataFrame(averages, columns=AVERAGE_COLUMNS),
        pd.DataFrame(fits).reindex(columns=FIT_COLUMNS),
    )


def _png(figure: Figure) -> str:
    stream = io.BytesIO()
    try:
        FigureCanvasAgg(figure).print_png(stream, pil_kwargs={"compress_level": 3})
        return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode(
            "ascii"
        )
    finally:
        figure.clear()


def _image(source: str, description: str) -> str:
    return '<img src="{0}" alt="{1}" loading="lazy">'.format(
        source, escape(description, quote=True)
    )


def _image_pair(sources: Tuple[str, ...], description: str) -> str:
    if len(sources) == 1:
        return (
            '<div class="preview-images">'
            + _image(sources[0], description + " - object channel (red) only")
            + "</div>"
        )
    return (
        '<div class="preview-images">'
        + _image(sources[0], description + " - dual channel")
        + _image(sources[1], description + " - object channel (red) only")
        + "</div>"
    )


def _msd_image(
    averages: pd.DataFrame, fits: pd.DataFrame, include_relative: bool = True
) -> str:
    motions = ("absolute", "relative") if include_relative else ("absolute",)
    figure = Figure(figsize=(11, 3 * len(motions)), dpi=110)
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(motions), 3, squeeze=False)
    for row_index, motion in enumerate(motions):
        for column, axis in enumerate(EnsembleMSDWidget.AXES):
            ax = axes[row_index, column]
            curve = averages[
                (averages["motion_type"] == motion) & (averages["axis"] == axis)
            ].sort_values("tau_s")
            curve = curve.iloc[: max(1, int(np.ceil(len(curve) * 0.25)))]
            fit = fits[(fits["motion_type"] == motion) & (fits["axis"] == axis)]
            if not curve.empty:
                ax.plot(
                    curve["tau_s"],
                    curve["MSD_mean_nm2"],
                    "o-",
                    color=EnsembleMSDWidget.AXIS_COLORS[axis],
                    linewidth=1.4,
                    markersize=3,
                    label="First 25% of lags",
                )
                ax.set_xlim(0, float(curve["tau_s"].max()))
            if not fit.empty:
                values = fit.iloc[0]
                start = max(
                    float(values["fit_tau_start_s"]), float(curve["tau_s"].min())
                )
                end = min(float(values["fit_tau_end_s"]), float(curve["tau_s"].max()))
                if start <= end:
                    tau = np.linspace(start, end, 150)
                    ax.plot(
                        tau,
                        2 * values["Dstar_nm"] * tau ** values["alpha"],
                        "--",
                        color="#222222",
                        label="Fitted model",
                    )
                ax.set_title(
                    "{0}: alpha={1:.4g}, D*={2:.5g}, R2={3:.4g}".format(
                        axis.upper(), values["alpha"], values["Dstar_nm"], values["r2"]
                    ),
                    fontsize=9,
                )
            else:
                ax.set_title(axis.upper(), fontsize=9)
                ax.text(
                    0.5,
                    0.5,
                    "No data" if curve.empty else "Insufficient fit lags",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    color="#666666",
                )
            ax.set_xlabel("Lag (s)")
            ax.set_ylabel("{0} MSD (nm^2)".format(motion.capitalize()))
            ax.grid(alpha=0.2)
            if not curve.empty:
                ax.legend(fontsize=7)
    figure.tight_layout()
    return _png(figure)


def _trajectory_image(
    coordinates: pd.DataFrame, dna_id: int, include_relative: bool = True
) -> str:
    figure = Figure(figsize=(10, 4), dpi=110)
    FigureCanvasAgg(figure)
    motions = [("Absolute", "abs_nm")]
    if include_relative:
        motions.append(("Cell-relative (QC-valid)", "rel_nm"))
    for column, (motion, suffix) in enumerate(motions, 1):
        ax = figure.add_subplot(1, len(motions), column, projection="3d")
        columns = ["{0}_{1}".format(axis, suffix) for axis in ("x", "y", "z")]
        subset = coordinates
        if suffix == "rel_nm":
            subset = subset[subset["registration_valid"].fillna(False)]
        subset = subset.dropna(subset=columns)
        if not subset.empty:
            ax.plot(
                *[subset[name].to_numpy(dtype=float) for name in columns],
                color=bead_color(dna_id),
                linewidth=1.2,
            )
            first = subset.iloc[0]
            ax.scatter(
                *[first[name] for name in columns], color="black", marker="o", s=18
            )
        else:
            ax.text2D(
                0.5, 0.5, "No valid coordinates", transform=ax.transAxes, ha="center"
            )
        ax.set_title("Object {0} - {1}".format(dna_id, motion), fontsize=10)
        ax.set_xlabel("x (nm)")
        ax.set_ylabel("y (nm)")
        ax.set_zlabel("z (nm)")
        for coordinate_axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            coordinate_axis.set_major_locator(MaxNLocator(nbins=3))
    figure.tight_layout()
    return _png(figure)


def coordinate_table(
    tracks: pd.DataFrame, relative: Optional[pd.DataFrame], frame_interval_s: float
) -> pd.DataFrame:
    if tracks.duplicated(["id", "frame"]).any():
        raise ValueError("Selected object tracks contain duplicate ID/frame rows")
    coordinates = tracks.copy().rename(
        columns={
            "id": "dna_id",
            "x": "x_abs_nm",
            "y": "y_abs_nm",
            "z": "z_abs_nm",
        }
    )
    coordinates.insert(2, "time_s", (coordinates["frame"] - 1) * frame_interval_s)
    relative_columns = ["x_rel_nm", "y_rel_nm", "z_rel_nm"]
    if relative is not None and not relative.empty:
        required = ["frame", "id", "registration_valid"] + relative_columns
        missing = set(required) - set(relative.columns)
        if missing:
            raise ValueError(
                "Relative tracks are missing columns: {0}".format(
                    ", ".join(sorted(missing))
                )
            )
        if "registration_missing" in relative:
            required.append("registration_missing")
        coordinates = coordinates.merge(
            relative[required].rename(columns={"id": "dna_id"}),
            on=["frame", "dna_id"],
            how="left",
            validate="one_to_one",
        )
    else:
        for column in relative_columns:
            coordinates[column] = np.nan
        coordinates["registration_valid"] = False
    return coordinates.sort_values(["dna_id", "frame"]).reset_index(drop=True)


def _preview_image(
    rgb: np.ndarray,
    points: pd.DataFrame,
    pixel_size: float,
    title: str,
    crop: bool = False,
) -> str:
    figure = Figure(figsize=(5, 5) if crop else (9, 7), dpi=110)
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    if crop:
        first = points.iloc[0]
        center_x = float(first["x"]) / pixel_size
        center_y = float(first["y"]) / pixel_size
        x0 = max(0, int(np.floor(center_x - 48)) - 1)
        y0 = max(0, int(np.floor(center_y - 48)) - 1)
        x1 = min(rgb.shape[1], int(np.ceil(center_x + 48)) + 2)
        y1 = min(rgb.shape[0], int(np.ceil(center_y + 48)) + 2)
        ax.imshow(
            rgb[y0:y1, x0:x1],
            origin="upper",
            interpolation="nearest",
            extent=(x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5),
        )
    else:
        ax.imshow(rgb, origin="upper", interpolation="nearest")
    for _, point in points.iterrows():
        dna_id = int(point["id"])
        x, y = float(point["x"]) / pixel_size, float(point["y"]) / pixel_size
        color = bead_color(dna_id)
        ax.plot(
            x,
            y,
            "o",
            markersize=7,
            markerfacecolor="none",
            markeredgecolor=color,
            markeredgewidth=1.5,
        )
        ax.annotate(
            str(dna_id),
            (x, y),
            xytext=(7, -7),
            textcoords="offset points",
            color="white",
            fontsize=11,
            fontweight="bold",
            bbox=dict(facecolor=color, edgecolor="none", alpha=0.85, pad=2),
        )
    if crop:
        first = points.iloc[0]
        x = float(first["x"]) / pixel_size
        y = float(first["y"]) / pixel_size
        ax.set_xlim(max(-0.5, x - 48), min(rgb.shape[1] - 0.5, x + 48))
        ax.set_ylim(min(rgb.shape[0] - 0.5, y + 48), max(-0.5, y - 48))
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    ax.set_title(title, fontsize=10)
    figure.tight_layout()
    return _png(figure)


def _preview_images(entry: dict) -> Tuple[Tuple[str, ...], dict, dict]:
    result = entry["video_result"]
    tracks = entry["tracks"]
    pixel_size = float(entry["meta"]["pixel_size_nm"])
    dna = cell = None
    try:
        dna = result.read_stack()
        cell = result.read_cell_stack()
        if (
            dna.ndim != 3
            or not len(dna)
            or (cell is not None and dna.shape != cell.shape)
        ):
            raise ValueError(
                "Preview channels must have matching nonempty T/Y/X shapes"
            )
        frames = tracks["frame"].to_numpy(dtype=float)
        if (
            not np.isfinite(frames).all()
            or not np.equal(frames, np.rint(frames)).all()
            or frames.min() < 1
            or frames.max() > len(dna)
        ):
            raise ValueError(
                "Track frames do not match the video's 1-based frame range"
            )
        x = tracks["x"].to_numpy(dtype=float) / pixel_size
        y = tracks["y"].to_numpy(dtype=float) / pixel_size
        if (
            not np.isfinite(x).all()
            or not np.isfinite(y).all()
            or (x < -0.5).any()
            or (x >= dna.shape[2] - 0.5).any()
            or (y < -0.5).any()
            or (y >= dna.shape[1] - 0.5).any()
        ):
            raise ValueError(
                "Selected object coordinates fall outside the preview image"
            )
        limits = (
            preview_channel_limits(dna),
            preview_channel_limits(cell) if cell is not None else None,
        )

        def image(frame):
            rgb = np.zeros(dna.shape[1:] + (3,), dtype=np.float32)
            rgb[..., 0] = normalize_preview_channel(dna[frame - 1], limits[0])
            if cell is not None:
                rgb[..., 1] = normalize_preview_channel(cell[frame - 1], limits[1])
            return rgb

        def image_pair(frame, points, title, crop=False):
            rgb = image(frame)
            if cell is None:
                return (
                    _preview_image(
                        rgb,
                        points,
                        pixel_size,
                        title + " - object channel (red) only",
                        crop=crop,
                    ),
                )
            merged = _preview_image(
                rgb, points, pixel_size, title + " - dual channel", crop=crop
            )
            rgb[..., 1] = 0
            red_only = _preview_image(
                rgb,
                points,
                pixel_size,
                title + " - object channel (red) only",
                crop=crop,
            )
            return merged, red_only

        counts = tracks.groupby("frame")["id"].nunique()
        frame = int(counts.idxmax())
        present = tracks[tracks["frame"] == frame]
        preview = image_pair(
            frame,
            present,
            "Frame {0} - {1}/{2} selected objects present".format(
                frame, len(present), tracks["id"].nunique()
            ),
        )
        thumbnails = {}
        preview_frames = {}
        for dna_id, trajectory in tracks.groupby("id"):
            first = trajectory.sort_values("frame").iloc[[0]]
            first_frame = int(first["frame"].iloc[0])
            thumbnails[int(dna_id)] = image_pair(
                first_frame,
                first,
                "Object {0} - first tracked frame {1}".format(int(dna_id), first_frame),
                crop=True,
            )
            preview_frames[int(dna_id)] = first_frame
        return (
            preview,
            thumbnails,
            {
                "overview_frame": frame,
                "overview_dna_ids": sorted(int(value) for value in present["id"]),
                "dna_first_frames": preview_frames,
            },
        )
    finally:
        mappings = {
            id(getattr(array, "_mmap")): getattr(array, "_mmap")
            for array in (dna, cell)
            if getattr(array, "_mmap", None) is not None
        }
        for mapping in mappings.values():
            if not mapping.closed:
                mapping.close()


def _json_value(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _table(title: str, frame: pd.DataFrame, tables: list) -> str:
    table_id = len(tables)
    tables.append(
        {
            "title": title,
            "columns": [
                TABLE_LABELS.get(column, str(column)) for column in frame.columns
            ],
            "rows": [
                [_json_value(value) for value in row]
                for row in frame.itertuples(index=False, name=None)
            ],
        }
    )
    return (
        '<section class="grid" data-table="{0}"><h3>{1}</h3>'
        '<div class="table-tools"><input type="search" aria-label="Filter {1}" '
        'placeholder="Filter rows..."><button data-action="copy">Copy table (TSV)</button>'
        '<button data-action="csv">Download CSV</button>'
        "<label>Rows <select><option>50</option><option>200</option>"
        "<option>1000</option></select></label>"
        '<button data-action="previous">Previous</button>'
        '<button data-action="next">Next</button>'
        '<span class="row-status" aria-live="polite"></span></div>'
        '<div class="table-scroll"><table><thead></thead><tbody></tbody></table></div>'
        "</section>"
    ).format(table_id, escape(title, quote=True))


STYLE = """
body { margin:0; color:#203040; background:#f4f6fa; font:15px system-ui,sans-serif; }
header,main,nav { padding:18px 24px; } header { background:#173652; color:white; }
h1 { margin:0 0 8px; font-size:25px; } h2 { margin-top:8px; }
nav { display:flex; flex-wrap:wrap; gap:8px; position:sticky; top:0;
  background:#e9eef5; z-index:2; border-bottom:1px solid #c8d2df; }
button,select,input { font:inherit; border:1px solid #aebccd; border-radius:4px;
  padding:6px 10px; background:white; color:#173652; }
button { cursor:pointer; } button[aria-selected="true"] { background:#245d88; color:white; }
button:disabled { opacity:.45; cursor:default; } img { max-width:100%; height:auto; }
.notice { background:#e9f2fa; padding:14px; border-left:4px solid #3979a8; }
.grid,details,.panel-card { background:white; border:1px solid #d5deea;
  border-radius:6px; padding:14px; margin:16px 0; min-width:0; }
.table-tools { display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin:10px 0; }
.table-scroll { overflow:auto; max-height:520px; }
table { border-collapse:collapse; width:100%; font-size:13px; }
th,td { border:1px solid #d5deea; padding:6px 9px; white-space:nowrap; text-align:left; }
th { position:sticky; top:0; background:#e6edf5; }
td.number { text-align:right; font-variant-numeric:tabular-nums; }
tbody tr:nth-child(even) { background:#f5f8fc; }
summary { cursor:pointer; font-size:19px; font-weight:600; }
.preview-images { display:grid; grid-template-columns:repeat(2,minmax(0,1fr));
  gap:12px; align-items:center; } .muted { color:#526579; }
#copy-status { position:fixed; bottom:12px; right:12px; background:#173652;
  color:white; padding:10px; z-index:5; } [hidden] { display:none !important; }
@media(max-width:850px) { .preview-images { display:block; } main { padding:12px; } }
"""

SCRIPT = r"""
const reportTables = JSON.parse(document.getElementById('report-tables').textContent);
const status = document.getElementById('copy-status');
let statusTimer;
function notify(message) {
  status.textContent = message; status.hidden = false;
  clearTimeout(statusTimer); statusTimer = setTimeout(() => { status.hidden = true; }, 5000);
}
function cellText(value) { return value === null ? '' : String(value); }
function spreadsheetText(value) {
  const text = cellText(value);
  return typeof value === 'string' && /^[=+\-@\t\r]/.test(text) ? "'" + text : text;
}
function quoted(value, delimiter) {
  const text = spreadsheetText(value);
  return text.includes(delimiter) || /["\r\n]/.test(text)
    ? '"' + text.replace(/"/g, '""') + '"' : text;
}
async function copyText(text) {
  if (navigator.clipboard && window.isSecureContext) {
    try { await navigator.clipboard.writeText(text); return; }
    catch (error) { /* Local-file clipboard permissions vary across browsers. */ }
  }
  const area = document.createElement('textarea');
  area.value = text; area.style.position = 'fixed'; area.style.left = '-10000px';
  document.body.append(area); area.select();
  const copied = document.execCommand('copy'); area.remove();
  if (!copied) throw new Error('Clipboard unavailable. Use Download CSV instead.');
}
document.querySelectorAll('.grid').forEach(block => {
  const data = reportTables[Number(block.dataset.table)];
  const input = block.querySelector('input'), size = block.querySelector('select');
  const head = block.querySelector('thead'), body = block.querySelector('tbody');
  const previous = block.querySelector('[data-action="previous"]');
  const next = block.querySelector('[data-action="next"]');
  let page = 0, filtered = data.rows, initialized = false;
  const tr = document.createElement('tr');
  data.columns.forEach(name => { const th = document.createElement('th'); th.textContent = name; tr.append(th); });
  head.append(tr);
  function render() {
    body.textContent = '';
    const count = Number(size.value), start = page * count;
    filtered.slice(start, start + count).forEach(row => {
      const tr = document.createElement('tr');
      row.forEach(value => {
        const td = document.createElement('td');
        td.textContent = typeof value === 'number' && !Number.isInteger(value)
          ? Number(value.toPrecision(9)).toString() : cellText(value);
        if (typeof value === 'number') {
          td.className = 'number'; td.title = String(value);
        }
        tr.append(td);
      });
      body.append(tr);
    });
    block.querySelector('.row-status').textContent = filtered.length
      ? `${start + 1}-${Math.min(start + count, filtered.length)} of ${filtered.length} rows`
      : '0 rows';
    previous.disabled = page === 0;
    next.disabled = start + count >= filtered.length;
    initialized = true;
  }
  block.reportRender = () => { if (!initialized) render(); };
  input.addEventListener('input', () => {
    const query = input.value.toLowerCase();
    filtered = data.rows.filter(row => row.some(value => cellText(value).toLowerCase().includes(query)));
    page = 0; render();
  });
  size.addEventListener('change', () => { page = 0; render(); });
  previous.addEventListener('click', () => { page--; render(); });
  next.addEventListener('click', () => { page++; render(); });
  block.querySelector('[data-action="copy"]').addEventListener('click', async () => {
    const rows = [data.columns, ...filtered];
    const text = rows.map(row => row.map(value => quoted(value, '\t')).join('\t')).join('\n');
    try { await copyText(text); notify(`Copied ${filtered.length} rows (all filtered rows, not just this page).`); }
    catch (error) { notify(error.message); }
  });
  block.querySelector('[data-action="csv"]').addEventListener('click', () => {
    const text = [data.columns, ...filtered].map(
      row => row.map(value => quoted(value, ',')).join(',')).join('\r\n');
    const url = URL.createObjectURL(new Blob(['\ufeff', text], {type:'text/csv;charset=utf-8'}));
    const link = document.createElement('a'); link.href = url;
    link.download = data.title.replace(/[^\w.-]+/g, '_') + '.csv';
    document.body.append(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
});
function renderVisible() {
  document.querySelectorAll('.grid').forEach(block => {
    if (block.closest('[hidden]')) return;
    const details = block.closest('details');
    if (!details || details.open) block.reportRender();
  });
}
document.querySelectorAll('[data-tab]').forEach(button => {
  button.addEventListener('click', () => {
    document.querySelectorAll('[data-panel]').forEach(panel => {
      panel.hidden = panel.dataset.panel !== button.dataset.tab;
    });
    document.querySelectorAll('[data-tab]').forEach(tab => {
      tab.setAttribute('aria-selected', String(tab === button));
    });
    renderVisible();
  });
});
document.querySelectorAll('details').forEach(details => {
  details.addEventListener('toggle', renderVisible);
});
renderVisible();
"""


def export_html_report(
    destination: str,
    entries: List[dict],
    records: pd.DataFrame,
    fit_fraction: float,
    progress: Optional[Callable[[str], None]] = None,
) -> None:
    """Export a frozen ensemble selection; never alter tracks, TIFFs, or metadata."""
    path = Path(destination)
    if path.suffix.lower() not in (".html", ".htm"):
        raise ValueError("Choose an .html or .htm report filename")
    active = [entry for entry in entries if not entry["tracks"].empty]
    if not active:
        raise ValueError("No included object tracks are available for this report")
    tables = []
    inventory = []
    panels = []
    tabs = [
        '<button role="tab" data-tab="summary" aria-selected="true">Summary</button>'
    ]
    averages, fits = summarize_msd(records, fit_fraction)
    include_relative = any(
        entry["meta"].get("cell_channel_name") is not None for entry in active
    )
    summary = [
        "<h2>Overall ensemble statistics</h2>",
        '<p class="notice">Original object IDs are preserved within each video; '
        "the same ID in another video is a different object. Only ensemble-included "
        "objects are exported. Coordinates are in nm; frames are 1-based; time_s is "
        "(frame - 1) times the video sampling interval. Relative analyses exclude "
        "registration-QC failures and positions without saved cell transforms. "
        "Relative z is unchanged: no axial cell correction "
        "is performed.</p>",
        "<p>MSD_i(tau) = 2 D_i* tau^alpha. D* has units nm^2/s^alpha. "
        "Ensembles are equal-weight means of per-object component MSDs at each tau. "
        "SD and SEM describe object contributors, not independent biological replicates. "
        "Fits use the first {0:g}% of lags with the app's positive-value rules; "
        "plots show only the first 25% of available lag points (rounded up), "
        "including the fitted model only within that display window. Numerical "
        "tables retain all available lags. Blank values mean "
        "unavailable; insufficient-lag tracks are not assigned a fit.</p>".format(
            fit_fraction
        ),
        _image(_msd_image(averages, fits, include_relative), "Ensemble MSD"),
        _table("Ensemble fit summary", fits, tables),
        _table("All ensemble lag values", averages, tables),
    ]
    for index, entry in enumerate(entries):
        result = entry["video_result"]
        tracks = entry["tracks"]
        ids = (
            sorted(int(value) for value in tracks["id"].unique())
            if not tracks.empty
            else []
        )
        inventory.append(
            {
                "video": result.video_path.name,
                "included_DNA_IDs": ", ".join(str(value) for value in ids),
                "included_DNA_count": len(ids),
                "status": entry.get("status", "Included"),
            }
        )
        if tracks.empty:
            continue
        if progress is not None:
            progress("Rendering report: {0}".format(result.video_path.name))
        meta = entry["meta"]
        for key in ("pixel_size_nm", "frame_interval_s"):
            if key not in meta:
                raise ValueError(
                    "{0}: missing {1}; save the acquisition calibration first".format(
                        result.video_path.name, key
                    )
                )
            value = float(meta[key])
            if not np.isfinite(value) or value <= 0:
                raise ValueError(
                    "{0}: {1} must be positive and finite".format(
                        result.video_path.name, key
                    )
                )
        coordinates = coordinate_table(
            entry.get("msd_tracks", tracks),
            entry["relative_tracks"],
            float(meta["frame_interval_s"]),
        )
        preview, thumbnails, preview_info = _preview_images(entry)
        video_records = (
            records[records["video"] == str(result.video_path)]
            if not records.empty
            else records
        )
        video_averages, video_fits = summarize_msd(video_records, fit_fraction)
        token = "video-{0}".format(index)
        name = escape(result.video_path.name)
        tabs.append(
            '<button role="tab" data-tab="{0}" aria-selected="false">{1}</button>'.format(
                token, name
            )
        )
        overview_ids = preview_info["overview_dna_ids"]
        missing = sorted(set(ids) - set(overview_ids))
        content = [
            '<section role="tabpanel" data-panel="{0}" hidden><h2>{1}</h2>'.format(
                token, name
            ),
            "<p>Included object IDs: <strong>{0}</strong>. Object channel: {1} (red); "
            "cell channel: {2} (green). Display scaling matches the app preview.</p>".format(
                ", ".join(str(value) for value in ids),
                escape(str(meta.get("dna_channel_name", "DNA"))),
                escape(
                    str(
                        meta.get("cell_channel_name")
                        or "not selected - absolute analysis only"
                    )
                ),
            ),
            "<p>MSD coordinates cover the full video. In the coordinate table, "
            "<code>msd_filled</code> marks positions added to the saved tracks "
            "by interpolation or endpoint extension.</p>",
            _image_pair(
                preview, "Labelled selected objects in " + result.video_path.name
            ),
            '<p class="muted">Overview frame {0} maximizes the number of selected '
            "objects present. Labels mark coordinates at this exact frame, not stale "
            "positions. {1}Each object below also has a snapshot at its own first "
            "tracked frame.</p>".format(
                preview_info["overview_frame"],
                (
                    "Not present in the overview frame: {0}. ".format(
                        ", ".join(str(value) for value in missing)
                    )
                )
                if missing
                else "",
            ),
            _image(
                _msd_image(
                    video_averages,
                    video_fits,
                    meta.get("cell_channel_name") is not None,
                ),
                "Per-video MSD",
            ),
            _table(result.stem + " - video fit summary", video_fits, tables),
            _table(result.stem + " - all video lag values", video_averages, tables),
        ]
        for dna_id in ids:
            dna_coordinates = coordinates[coordinates["dna_id"] == dna_id]
            dna_records = (
                video_records[video_records["bead_id"] == dna_id]
                if not video_records.empty
                else video_records
            )
            dna_averages, dna_fits = summarize_msd(dna_records, fit_fraction)
            title = "{0} - Object {1}".format(result.stem, dna_id)
            content.extend(
                [
                    "<details><summary>Object {0} - coordinates and MSD</summary>".format(
                        dna_id
                    ),
                    _image_pair(
                        thumbnails[dna_id],
                        "Object {0}, frame {1}".format(
                            dna_id, preview_info["dna_first_frames"][dna_id]
                        ),
                    ),
                    _image(
                        _trajectory_image(
                            dna_coordinates,
                            dna_id,
                            meta.get("cell_channel_name") is not None,
                        ),
                        title + " 3D trajectories",
                    ),
                    _image(
                        _msd_image(
                            dna_averages,
                            dna_fits,
                            meta.get("cell_channel_name") is not None,
                        ),
                        title + " MSD",
                    ),
                    _table(title + " - fit summary", dna_fits, tables),
                    _table(title + " - 3D coordinates", dna_coordinates, tables),
                    _table(title + " - all MSD lag values", dna_averages, tables),
                    "</details>",
                ]
            )
        metadata = pd.DataFrame(
            [
                {"setting": str(key), "value": json.dumps(value, ensure_ascii=True)}
                for key, value in sorted(meta.items())
                if key not in ("beads", "rois", "manual_rois")
            ]
        )
        content.extend(
            [
                _table(result.stem + " - processing metadata", metadata, tables),
                "</section>",
            ]
        )
        panels.append("".join(content))
    summary.insert(
        2, _table("Selected video inventory", pd.DataFrame(inventory), tables)
    )
    summary.insert(
        0,
        "<p>{0} selected videos; {1} videos with included objects; "
        "{2} included object tracks.</p>".format(
            len(entries),
            len(active),
            sum(entry["tracks"]["id"].nunique() for entry in active),
        ),
    )
    payload = (
        json.dumps(tables, ensure_ascii=True, allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    document = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Object motion analysis report</title><style>"
        + STYLE
        + "</style></head><body><header><h1>Object motion analysis report</h1>"
        "<div>Exported "
        + escape(datetime.now().astimezone().isoformat(timespec="seconds"))
        + " | Offline report: all images and tables are embedded.</div></header>"
        '<nav role="tablist" aria-label="Report videos">'
        + "".join(tabs)
        + "</nav><main><noscript>Enable JavaScript to switch video tabs and view, copy, "
        'or download numerical tables.</noscript><section role="tabpanel" '
        'data-panel="summary">'
        + "".join(summary)
        + "</section>"
        + "".join(panels)
        + '</main><div id="copy-status" role="status" hidden></div>'
        '<script id="report-tables" type="application/json">'
        + payload
        + "</script><script>"
        + SCRIPT
        + "</script></body></html>"
    )
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=".dna-report-",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(document)
        os.replace(str(temporary), str(path))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def export_html_report_subprocess(
    destination: str,
    entries: List[dict],
    records: pd.DataFrame,
    fit_fraction: float,
    progress: Optional[Callable[[str], None]] = None,
) -> None:
    """Keep Matplotlib's native rendering state separate from the live GUI."""
    path = Path(destination)
    with tempfile.TemporaryDirectory(
        prefix=".dna-report-", dir=str(path.parent)
    ) as folder:
        staged = Path(folder) / path.name
        snapshot = Path(folder) / "snapshot.pkl"
        with snapshot.open("wb") as stream:
            try:
                pickle.dump(
                    {
                        "destination": str(staged),
                        "entries": entries,
                        "records": records,
                        "fit_fraction": fit_fraction,
                    },
                    stream,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            except pickle.PickleError as error:
                raise ValueError(
                    "Cannot snapshot report data: {0}".format(error)
                ) from error
        environment = os.environ.copy()
        package_root = str(Path(__file__).resolve().parent.parent)
        environment["PYTHONPATH"] = os.pathsep.join(
            [package_root]
            + ([environment["PYTHONPATH"]] if environment.get("PYTHONPATH") else [])
        )
        environment["MPLBACKEND"] = "Agg"
        with tempfile.TemporaryFile() as diagnostics:
            with subprocess.Popen(
                [sys.executable, "-u", "-m", "main_workbench.report", str(snapshot)],
                env=environment,
                stdout=subprocess.PIPE,
                stderr=diagnostics,
                universal_newlines=True,
            ) as process:
                for line in process.stdout:
                    if progress is not None:
                        progress(line.rstrip())
                returncode = process.wait()
            diagnostics.seek(0)
            messages = diagnostics.read().decode("utf-8", errors="replace").strip()
        if returncode != 0:
            reason = (
                "terminated by signal {0}".format(-returncode)
                if returncode < 0
                else "exited with code {0}".format(returncode)
            )
            raise RuntimeError(
                "HTML report renderer {0}.\n{1}".format(
                    reason, messages or "No additional diagnostics were produced."
                )
            )
        if messages and progress is not None:
            progress("Report renderer diagnostics:\n" + messages)
        if not staged.is_file():
            raise RuntimeError("HTML report renderer produced no report file.")
        os.replace(str(staged), str(path))


def _main():
    import argparse

    parser = argparse.ArgumentParser(description="Internal HTML report renderer")
    parser.add_argument("snapshot", type=Path)
    arguments = parser.parse_args()
    # Only the parent exporter creates these private, same-version snapshots.
    with arguments.snapshot.open("rb") as stream:
        payload = pickle.load(stream)
    export_html_report(**payload, progress=lambda message: print(message, flush=True))


if __name__ == "__main__":
    _main()
