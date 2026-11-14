"""Correlated-Gaussian noise matching with explicit, reproducible SNR regions."""

import json
import math
import shutil
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
import tifffile
from scipy.ndimage import gaussian_filter

from .roi import ROI_SIZE, plan_rois_for_stack

NOISE_MODELS = ("corr_gaussian",)


@dataclass
class NoiseOptions:
    percentile: float = 95.0
    max_frames_per_video: int = 12
    roi_cutoff_rel: float = 1.5
    signal_radius_px: float = 0.0
    background_inner_radius_px: float = 45.0
    background_outer_radius_px: float = 0.0
    signal_percentile: float = 99.5
    background_smooth_sigma: float = 3.0
    highpass_sigma: float = 2.0
    smooth_sigma: float = 0.2
    noise_scale: float = 1.0
    target_snr: float = 0.0
    seed: int = 0

    def validate(self):
        for key, value in asdict(self).items():
            if not math.isfinite(value):
                raise ValueError(f"Noise parameter {key} must be finite.")
        if not 0 <= self.percentile <= 100 or not 0 < self.signal_percentile <= 100:
            raise ValueError("Noise and signal percentiles must lie between 0 and 100.")
        for key in ("max_frames_per_video", "seed"):
            value = getattr(self, key)
            if value != int(value) or value < (
                1 if key == "max_frames_per_video" else 0
            ):
                raise ValueError(
                    f"{key} must be a nonnegative integer (sampling needs at least one frame)."
                )
        if (
            self.roi_cutoff_rel <= 0
            or self.background_smooth_sigma <= 0
            or self.highpass_sigma <= 0
        ):
            raise ValueError(
                "Detection cutoff and background/high-pass smoothing must be positive."
            )
        if (
            min(
                self.signal_radius_px,
                self.background_inner_radius_px,
                self.background_outer_radius_px,
                self.smooth_sigma,
                self.noise_scale,
                self.target_snr,
            )
            < 0
        ):
            raise ValueError(
                "Noise radii, correlation, scale and target SNR cannot be negative."
            )
        if (
            self.background_outer_radius_px
            and self.background_outer_radius_px <= self.background_inner_radius_px
        ):
            raise ValueError(
                "The background outer radius must exceed its inner radius, or be zero."
            )


@dataclass
class NoiseProfile:
    target_folder: str
    out_dir: str
    percentile: float
    n_videos: int
    n_frames_sampled: int
    target_sigma_raw: float
    target_sigma_rel: float
    target_frame_path: str
    target_frame_index: int
    stats: dict
    profile_json: str
    target_plot: str


@dataclass
class PreparedDataset:
    source_data_root: str
    output_data_root: str
    profile_json: str
    n_train_noised: int
    n_test_noised: int
    sigma_rel: float
    preview_plot: str
    stats_json: str
    preview_images: list[str] = field(default_factory=list)
    preview_original_snr: list[float] = field(default_factory=list)
    preview_examples: list[dict] = field(default_factory=list)


def find_tiff_videos(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Target video folder not found: {folder}")
    return sorted(
        path
        for path in folder.iterdir()
        if path.suffix.lower() in (".tif", ".tiff") and path.is_file()
    )


def _image(image):
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 2 or not image.size or not np.isfinite(image).all():
        raise ValueError("Noise matching requires a nonempty finite 2D image.")
    return image


def _normalize_stack_like_inference(stack):
    array = np.asarray(stack, dtype=np.float64)
    if array.ndim == 2:
        array = array[None]
    if array.ndim != 3 or not array.size or not np.isfinite(array).all():
        raise ValueError("Target TIFFs must contain finite TYX image stacks.")
    std = float(np.std(array))
    if std < 1e-9:
        raise ValueError(
            "A constant target stack cannot define a noise-matching profile."
        )
    return (array - float(np.mean(array))) / std


def _robust_frame_scale(frame):
    array = _image(frame)
    low, high = np.percentile(array, [1.0, 99.0])
    scale = float(high - low)
    if scale < 1e-9:
        scale = float(np.std(array))
    return max(scale, 1e-9)


def _highpass_noise_sigma(frame, sigma=2.0):
    array = _image(frame)
    residual = array - gaussian_filter(array, sigma=sigma)
    result = 1.4826 * np.median(np.abs(residual - np.median(residual)))
    return float(np.std(residual) if result < 1e-9 else result)


def _background_residual(frame, smooth_sigma=3.0):
    array = _image(frame)
    return array - gaussian_filter(array, sigma=smooth_sigma)


def _snr_masks(shape, options):
    height, width = shape
    yy, xx = np.ogrid[:height, :width]
    radius_squared = (xx - (width - 1) / 2.0) ** 2 + (yy - (height - 1) / 2.0) ** 2
    signal = (
        np.ones(shape, dtype=bool)
        if not options.signal_radius_px
        else radius_squared <= options.signal_radius_px**2
    )
    background = radius_squared > options.background_inner_radius_px**2
    if options.background_outer_radius_px:
        background &= radius_squared <= options.background_outer_radius_px**2
    if not signal.any() or not background.any():
        raise ValueError(
            "The chosen signal/background regions contain no pixels. Reduce their radii."
        )
    return signal, background


def _crop_snr_stats(image, options=None):
    options = options or NoiseOptions()
    options.validate()
    array = _image(image)
    signal_mask, bg_mask = _snr_masks(array.shape, options)
    background = array[bg_mask]
    residual = _background_residual(array, options.background_smooth_sigma)[bg_mask]
    bg_median = float(np.median(background))
    mad = float(np.median(np.abs(residual - np.median(residual))))
    noise = 1.4826 * mad
    if noise < 1e-12:
        noise = float(np.std(residual))
    peak = float(np.percentile(array[signal_mask], options.signal_percentile))
    signal = peak - bg_median
    return {
        "bg_median": bg_median,
        "bg_std": float(np.std(background)),
        "bg_noise_sigma": noise,
        "bead_peak_p995": peak,
        "bead_signal_over_bg": signal,
        "snr": signal / max(noise, 1e-9),
        "contrast_over_bg": signal / max(abs(bg_median), 1e-9),
    }


def _add_matched_noise(
    image,
    sigma_rel,
    rng,
    noise_model="corr_gaussian",
    noise_scale=1.0,
    absolute_sigma=None,
    target_bg_median=None,
    smooth_sigma=0.2,
    target_snr=None,
    options=None,
):
    if noise_model != "corr_gaussian":
        raise ValueError("Only correlated-Gaussian noise matching is supported.")
    options = options or NoiseOptions()
    replace(
        options,
        noise_scale=noise_scale,
        smooth_sigma=smooth_sigma,
        target_snr=target_snr or 0.0,
    ).validate()
    image = _image(image)
    bg_offset = 0.0
    if target_bg_median is not None:
        bg_offset = (
            float(target_bg_median) - _crop_snr_stats(image, options)["bg_median"]
        )
        image = image + bg_offset
    before = _crop_snr_stats(image, options)
    effective_snr = (
        float(target_snr) / noise_scale if target_snr and noise_scale else 0.0
    )
    if effective_snr > 0:
        desired = abs(before["bead_signal_over_bg"]) / effective_snr
        target_sigma = float(
            np.sqrt(max(desired**2 - before["bg_noise_sigma"] ** 2, 0.0))
        )
    elif absolute_sigma is not None:
        target_sigma = float(absolute_sigma) * noise_scale
    else:
        target_sigma = float(sigma_rel) * _robust_frame_scale(image) * noise_scale
    if not math.isfinite(target_sigma) or target_sigma < 0:
        raise ValueError(
            "The requested Gaussian noise sigma must be finite and nonnegative."
        )
    noise = np.zeros_like(image)
    if target_sigma >= 1e-12:
        raw = rng.normal(loc=0.0, scale=1.0, size=image.shape)
        smooth = gaussian_filter(raw, sigma=float(smooth_sigma))
        smooth -= float(np.mean(smooth))
        std = float(np.std(smooth))
        if std <= 1e-12:
            raise ValueError(
                "Correlation smoothing removed all noise variation; reduce its sigma."
            )
        noise += smooth / std * target_sigma
        if effective_snr > 0 and before["snr"] > effective_snr:
            low, high = 0.0, 1.0
            for _ in range(8):
                if (
                    _crop_snr_stats(image + high * noise, options)["snr"]
                    <= effective_snr
                ):
                    break
                high *= 2.0
            for _ in range(14):
                middle = 0.5 * (low + high)
                if (
                    _crop_snr_stats(image + middle * noise, options)["snr"]
                    > effective_snr
                ):
                    low = middle
                else:
                    high = middle
            noise = high * noise
    after = _crop_snr_stats(image + noise, options)["snr"]
    return image + noise, {
        "noise_model": noise_model,
        "noise_scale": noise_scale,
        "target_sigma": target_sigma,
        "actual_sigma": float(np.std(noise)),
        "gaussian_sigma": target_sigma,
        "bg_offset": bg_offset,
        "smooth_sigma": smooth_sigma,
        "target_snr": effective_snr,
        "snr_before": before["snr"],
        "snr_after_scale": after,
    }


def _sample_indices(stack, maximum):
    return np.unique(
        np.linspace(0, len(stack) - 1, min(len(stack), maximum)).round().astype(int)
    )


def _collect_target_roi_examples(
    target_folder,
    percentile=95.0,
    max_frames_per_video=12,
    n_examples=999999,
    roi_cutoff_rel=1.5,
    progress=None,
    options=None,
):
    options = options or NoiseOptions(
        percentile=percentile,
        max_frames_per_video=max_frames_per_video,
        roi_cutoff_rel=roi_cutoff_rel,
    )
    options.validate()
    manifest_path = Path(target_folder) / "manifest.json"
    sources = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        sources = {item["staged_tiff"]: item for item in manifest["staged_rois"]}
    examples = []
    for path in find_tiff_videos(target_folder):
        if progress:
            progress(f"Measuring reviewed target ROI: {path.name}")
        stack = _normalize_stack_like_inference(tifffile.imread(path))
        samples = [
            (int(index), _highpass_noise_sigma(stack[index], options.highpass_sigma))
            for index in _sample_indices(stack, options.max_frames_per_video)
        ]
        level = float(
            np.percentile([sigma for _, sigma in samples], options.percentile)
        )
        index, _ = min(samples, key=lambda item: abs(item[1] - level))
        if stack.shape[1:] == (ROI_SIZE, ROI_SIZE):
            x0 = y0 = 0
            count = 1
        else:
            rois, beads, _ = plan_rois_for_stack(
                stack, cutoff_rel=options.roi_cutoff_rel
            )
            if not rois:
                raise ValueError(f"No usable 176 x 176 target ROI: {path}")
            brightest = int(np.argmax([bead[2] for bead in beads]))
            roi = next((roi for roi in rois if brightest in roi.bead_indices), rois[0])
            x0, y0, count = roi.x0, roi.y0, len(beads)
        image = stack[index, y0 : y0 + ROI_SIZE, x0 : x0 + ROI_SIZE]
        if image.shape != (ROI_SIZE, ROI_SIZE):
            raise ValueError(f"Target ROI must be 176 x 176: {path}")
        sigma = _highpass_noise_sigma(image, options.highpass_sigma)
        snr = _crop_snr_stats(image, options)
        examples.append(
            {
                "image": image,
                "stats": {
                    "target_video": path.name,
                    "target_video_path": str(path.resolve()),
                    "target_frame": index + 1,
                    "n_frames_sampled": len(samples),
                    "target_roi_x0": int(x0),
                    "target_roi_y0": int(y0),
                    "target_n_detected_beads": count,
                    "target_noise_sigma_raw": sigma,
                    "target_noise_sigma_rel": sigma / _robust_frame_scale(image),
                    "target_bg_median": snr["bg_median"],
                    "target_snr": snr["snr"],
                    "target_bg_noise_sigma": snr["bg_noise_sigma"],
                    "target_bead_signal_over_bg": snr["bead_signal_over_bg"],
                },
            }
        )
        if path.name in sources:
            staged = sources[path.name]
            examples[-1]["stats"].update(
                source_video=staged["source"]["video"],
                source_roi_index=staged["roi_index"],
            )
        if progress:
            progress(
                f"Target ROI {path.name}, frame {index + 1}: measured SNR {snr['snr']:.3f}."
            )
        if len(examples) >= n_examples:
            break
    if not examples:
        raise FileNotFoundError(f"No target TIFFs found: {target_folder}")
    return examples


def _select_snr_reference(examples, progress=None):
    if not examples:
        raise ValueError("No target ROI SNR measurements are available.")
    if any(
        not math.isfinite(item["stats"]["target_snr"])
        or item["stats"]["target_snr"] <= 0
        for item in examples
    ):
        raise ValueError(
            "Every target ROI needs a positive finite SNR; review its object ROI and signal/background regions."
        )
    ranked = sorted(examples, key=lambda item: item["stats"]["target_snr"])
    for rank, item in enumerate(ranked, start=1):
        item["stats"]["snr_rank"] = rank
    reference = ranked[0]
    if progress:
        if len(ranked) == 1:
            progress("Only one target ROI is available; using its measured SNR.")
        stats = reference["stats"]
        progress(
            f"Selected target reference: SNR {stats['target_snr']:.3f}, rank {stats['snr_rank']}/{len(ranked)} (lowest SNR first), {stats['target_video']}."
        )
    return reference


def find_target_reference_noise(
    target_folder,
    percentile=95.0,
    max_frames_per_video=12,
    roi_cutoff_rel=1.5,
    progress=None,
    options=None,
):
    examples = _collect_target_roi_examples(
        target_folder,
        percentile,
        max_frames_per_video,
        roi_cutoff_rel=roi_cutoff_rel,
        progress=progress,
        options=options,
    )
    reference = _select_snr_reference(examples, progress)
    return reference["stats"]["target_noise_sigma_raw"], reference["stats"]


def profile_target_noise(
    target_folder,
    out_dir,
    percentile=95.0,
    max_frames_per_video=12,
    normalization_mode="per_video",
    progress=None,
    options=None,
    examples=None,
):
    if normalization_mode != "per_video":
        raise ValueError("Target noise profiling requires per-video normalization.")
    options = options or NoiseOptions(
        percentile=percentile, max_frames_per_video=max_frames_per_video
    )
    options.validate()
    out_dir = Path(out_dir)
    if examples is None:
        examples = _collect_target_roi_examples(
            target_folder, progress=progress, options=options
        )
    reference = _select_snr_reference(examples, progress)
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in examples:
        item["stats"]["is_reference"] = item is reference
    rows = pd.DataFrame([item["stats"] for item in examples])
    rows.to_csv(out_dir / "target_noise_samples.csv", index=False)
    np.save(out_dir / "reference.npy", reference["image"])
    np.save(
        out_dir / "target_examples.npy",
        np.stack([item["image"] for item in examples]),
    )
    sigma = reference["stats"]["target_noise_sigma_raw"]
    sigma_rel = reference["stats"]["target_noise_sigma_rel"]
    path = out_dir / "target_noise_profile.json"
    payload = {
        "target_folder": str(target_folder),
        "target_sigma_raw": sigma,
        "target_sigma_rel": sigma_rel,
        "reference": reference["stats"],
        "reference_selection": {
            "rule": "lowest_snr",
            "requested_rank": 1,
            "selected_rank": reference["stats"]["snr_rank"],
            "n_targets": len(examples),
        },
        "reference_image": str(out_dir / "reference.npy"),
        "target_examples_image": str(out_dir / "target_examples.npy"),
        "target_examples": [item["stats"] for item in examples],
        "noise_seed_mode": "per_image_v1",
        "noise_options": asdict(options),
        "normalization": {"mode": "per_video"},
        "n_videos": len(examples),
        "n_frames_sampled": int(rows["n_frames_sampled"].sum()),
        "stats": reference["stats"],
    }
    path.write_text(json.dumps(payload, indent=2))
    return NoiseProfile(
        str(target_folder),
        str(out_dir),
        options.percentile,
        len(examples),
        int(rows["n_frames_sampled"].sum()),
        sigma,
        sigma_rel,
        reference["stats"]["target_video_path"],
        reference["stats"]["target_frame"] - 1,
        reference["stats"],
        str(path),
        "",
    )


def _mat_id(name):
    stem = Path(name).stem
    digits = (
        stem[2:] if stem.startswith("im") else stem[1:] if stem.startswith("I") else ""
    )
    if not digits.isdigit() or int(digits) < 1:
        raise ValueError(f"Expected imN.mat or IN.mat with a positive image ID: {name}")
    return int(digits)


def _clean_image_files(folder):
    files = sorted(
        [*folder.glob("im*.mat"), *folder.glob("I*.mat")],
        key=lambda path: _mat_id(path.name),
    )
    if not files:
        raise FileNotFoundError(f"No clean GT images found: {folder}")
    identifiers = [_mat_id(path.name) for path in files]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError(f"Duplicate clean GT image IDs in {folder}.")
    return files


def gt_preview_label(example):
    identifier = example.get("id")
    source = example.get("source_video")
    frame = example.get("source_frame")
    if (
        isinstance(identifier, bool)
        or not isinstance(identifier, int)
        or identifier < 1
        or (source is not None and (not isinstance(source, str) or not source.strip()))
        or (
            frame is not None
            and (isinstance(frame, bool) or not isinstance(frame, int) or frame < 1)
        )
    ):
        raise ValueError("The GT preview source/frame provenance is invalid.")
    return (
        f"{source or 'source unknown'}"
        + (f" / frame {frame}" if frame is not None else " / frame unknown")
        + f" / image {identifier}"
    )


def select_gt_preview(source, count, progress=None):
    source = Path(source)
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(
            "The number of GT preview examples must be a positive integer."
        )
    identifiers = [
        _mat_id(path.name)
        for path in _clean_image_files(source / "data_train" / "clean")
    ]
    examples = {
        identifier: {"id": identifier, "source_video": None, "source_frame": None}
        for identifier in identifiers
    }
    manifest = source / "sample_manifest.csv"
    metadata = source / "data_train" / "label_metadata.csv"
    if manifest.is_file() or metadata.is_file():
        path = manifest if manifest.is_file() else metadata
        rows = pd.read_csv(path, dtype={"base_name": str})
        required = {"file_id", "base_name", "source_frame"}
        if path == manifest:
            required.add("split")
        if not required.issubset(rows.columns):
            raise ValueError(f"GT provenance is missing required columns: {path}")
        if path == manifest:
            rows = rows[rows["split"] == "train"]
        elif "dataset_split" in rows:
            rows = rows[rows["dataset_split"] == "train"]
        rows = rows[["file_id", "base_name", "source_frame"]].drop_duplicates()
        for row in rows.itertuples(index=False):
            if (
                not pd.notna(row.file_id)
                or not math.isfinite(float(row.file_id))
                or float(row.file_id) != int(row.file_id)
                or int(row.file_id) < 1
                or not isinstance(row.base_name, str)
                or not row.base_name.strip()
                or not pd.notna(row.source_frame)
                or not math.isfinite(float(row.source_frame))
                or float(row.source_frame) != int(row.source_frame)
                or int(row.source_frame) < 1
            ):
                raise ValueError(f"Invalid GT source/frame provenance in {path}.")
            identifier = int(row.file_id)
            if identifier not in examples:
                continue
            example = examples[identifier]
            if example["source_video"] is not None:
                raise ValueError(
                    f"Conflicting GT source/frame provenance for image {identifier}."
                )
            example.update(
                source_video=row.base_name, source_frame=int(row.source_frame)
            )
        if any(example["source_video"] is None for example in examples.values()):
            raise ValueError(
                f"GT provenance does not cover every training image: {path}"
            )
        groups = {}
        for example in examples.values():
            groups.setdefault(example["source_video"], []).append(example)
        sources = sorted(groups)
        positions = np.rint(
            np.linspace(0, len(sources) - 1, min(count, len(sources)))
        ).astype(int)
        selected = [
            groups[sources[position]][len(groups[sources[position]]) // 2]
            for position in positions
        ]
        if progress:
            progress(
                f"GT preview: {len(selected)} distinct training source videos available "
                f"in the selection ({len(sources)} in the corpus)."
            )
        if len(selected) < min(count, len(identifiers)):
            remaining = [
                example for example in examples.values() if example not in selected
            ]
            needed = min(count, len(identifiers)) - len(selected)
            positions = np.rint(np.linspace(0, len(remaining) - 1, needed)).astype(int)
            selected.extend(remaining[position] for position in positions)
            if progress:
                progress(
                    "Fewer source videos than preview slots; remaining examples reuse known sources."
                )
        return selected
    positions = np.rint(
        np.linspace(0, len(identifiers) - 1, min(count, len(identifiers)))
    ).astype(int)
    if progress:
        progress(
            "GT source-video provenance is unavailable; using spread image IDs, not claiming distinct videos."
        )
    return [examples[identifiers[position]] for position in positions]


def _select_target_gallery_examples(examples):
    if not examples or any(
        not math.isfinite(item["stats"]["target_snr"])
        or item["stats"]["target_snr"] <= 0
        for item in examples
    ):
        raise ValueError("Target preview examples need positive finite SNR values.")
    ranked = sorted(examples, key=lambda item: -item["stats"]["target_snr"])
    fractions = (
        (0, 0.33, 0.66, 1) if len(ranked) >= 4 else np.linspace(0, 1, len(ranked))
    )
    positions = np.rint(np.asarray(fractions) * (len(ranked) - 1)).astype(int)
    return [ranked[position] for position in positions]


def prepare_noised_dataset(
    source_data_root,
    output_data_root,
    profile_json,
    seed=0,
    noise_model="corr_gaussian",
    noise_scale=1.0,
    smooth_sigma=0.2,
    sigma_rel_override=None,
    absolute_sigma_override=None,
    target_bg_median_override=None,
    target_snr_override=None,
    progress=None,
    options=None,
    preview_count: int | None = None,
):
    if noise_model != "corr_gaussian":
        raise ValueError("Only correlated-Gaussian noise matching is supported.")
    options = options or NoiseOptions(
        seed=seed, noise_scale=noise_scale, smooth_sigma=smooth_sigma
    )
    options.validate()
    source, output = Path(source_data_root), Path(output_data_root)
    if output.resolve().is_relative_to(source.resolve()):
        raise ValueError("The prepared dataset must be outside the source GT dataset.")
    if output.exists():
        raise FileExistsError(
            "Choose a new preparation directory; existing data is not overwritten."
        )
    if preview_count is not None and (
        isinstance(preview_count, bool)
        or not isinstance(preview_count, int)
        or preview_count < 1
    ):
        raise ValueError(
            "The preview must contain a positive integer number of examples."
        )
    profile = json.loads(Path(profile_json).read_text())
    seed_mode = profile.get("noise_seed_mode", "sequential")
    if seed_mode not in ("sequential", "per_image_v1"):
        raise ValueError(f"Unsupported adaptive noise seed mode: {seed_mode}")
    reference_image = _image(np.load(profile["reference_image"], allow_pickle=False))
    target_examples = None
    if "target_examples_image" in profile or "target_examples" in profile:
        if not {"target_examples_image", "target_examples"}.issubset(profile):
            raise ValueError("The saved target preview gallery is incomplete.")
        target_images = np.load(profile["target_examples_image"], allow_pickle=False)
        if (
            target_images.shape != (len(profile["target_examples"]), ROI_SIZE, ROI_SIZE)
            or not np.isfinite(target_images).all()
        ):
            raise ValueError("The saved target images do not match their ROI metadata.")
        target_examples = [
            {"image": image, "stats": stats}
            for image, stats in zip(target_images, profile["target_examples"])
        ]
        _select_target_gallery_examples(target_examples)
    elif progress:
        progress(
            "This older profile contains only its saved target reference image; create a new preview to compare the target range."
        )
    preview_examples = (
        select_gt_preview(source, preview_count, progress)
        if preview_count is not None and seed_mode == "per_image_v1"
        else []
    )
    sigma_rel = (
        profile["target_sigma_rel"]
        if sigma_rel_override is None
        else sigma_rel_override
    )
    if preview_count is None:
        if progress:
            progress(
                "Copying the full labelled GT dataset for training; source files are unchanged."
            )
        shutil.copytree(source, output)
    else:
        output.mkdir(parents=True)
    rng = np.random.RandomState(options.seed) if seed_mode == "sequential" else None
    rows, counts = [], []
    splits = ("data_train", "data_test") if preview_count is None else ("data_train",)
    for split_index, split in enumerate(splits):
        clean = (output if preview_count is None else source) / split / "clean"
        files = _clean_image_files(clean)
        if preview_count is not None:
            if seed_mode == "per_image_v1":
                by_id = {_mat_id(path.name): path for path in files}
                files = [by_id[example["id"]] for example in preview_examples]
            else:
                files = files[:preview_count]
                preview_examples = [
                    {
                        "id": _mat_id(path.name),
                        "source_video": None,
                        "source_frame": None,
                    }
                    for path in files
                ]
        (output / split / "noise").mkdir(parents=True, exist_ok=True)
        if progress:
            progress(
                f"Adding matched noise to {len(files)} {split} images"
                + (" (preview examples only)." if preview_count is not None else ".")
            )
        for index, path in enumerate(files, start=1):
            image = sio.loadmat(path)["I0"]
            sample_rng = (
                rng
                if rng is not None
                else np.random.RandomState(
                    np.random.SeedSequence(
                        [options.seed, split_index, _mat_id(path.name)]
                    ).generate_state(1)[0]
                )
            )
            reference = profile["reference"]
            snr = (
                target_snr_override
                if target_snr_override is not None
                else (options.target_snr or reference["target_snr"])
            )
            noisy, info = _add_matched_noise(
                image,
                sigma_rel,
                sample_rng,
                noise_scale=options.noise_scale,
                smooth_sigma=options.smooth_sigma,
                absolute_sigma=absolute_sigma_override,
                target_bg_median=reference["target_bg_median"]
                if target_bg_median_override is None
                else target_bg_median_override,
                target_snr=snr,
                options=options,
            )
            noise_path = output / split / "noise" / f"im{_mat_id(path.name)}.mat"
            sio.savemat(noise_path, {"g": noisy.astype(np.float32)})
            rows.append(
                {
                    "split": split,
                    "id": _mat_id(path.name),
                    "clean_path": str(path),
                    "noise_path": str(noise_path),
                    **info,
                }
            )
            if progress and (index == 1 or index % 100 == 0 or index == len(files)):
                progress(f"Noise matching {split}: {index}/{len(files)} images.")
        counts.append(len(files))
        if progress:
            progress(
                f"Prepared {len(files)} {split} images with correlated Gaussian noise."
            )
    stats_path = output / "adaptive_noise_stats.json"
    stats_path.write_text(json.dumps(rows, indent=2))
    shutil.copy2(profile_json, output / "target_noise_profile.json")
    preview_rows = rows[:1] if preview_count is None else rows
    if preview_count is None:
        preview_examples = [
            {"id": row["id"], "source_video": None, "source_frame": None}
            for row in preview_rows
        ]
    preview_images = []
    for index, row in enumerate(preview_rows):
        preview = output / (
            "noise_matching_preview.png"
            if index == 0
            else f"noise_matching_preview_{row['id']}.png"
        )
        _plot_matching_preview(
            sio.loadmat(row["clean_path"])["I0"],
            sio.loadmat(row["noise_path"])["g"],
            reference_image,
            options,
            rows,
            preview,
            example_id=row["id"],
            preview_only=preview_count is not None,
            reference_label=(
                f"Lowest target SNR {profile['reference']['target_snr']:.2f}"
                if profile.get("reference_selection", {}).get("rule") == "lowest_snr"
                and profile["reference_selection"]["selected_rank"] == 1
                else f"Saved target reference SNR {profile['reference']['target_snr']:.2f}"
            ),
            target_examples=target_examples,
            example_label=gt_preview_label(preview_examples[index]),
        )
        preview_images.append(str(preview))
        if progress and preview_count is not None:
            progress(
                f"Rendered preview example {index + 1}/{len(preview_rows)} (GT image {row['id']})."
            )
    skipped = sum(row["actual_sigma"] < 1e-12 for row in rows)
    if skipped and progress:
        progress(
            f"Notice: {skipped} source images needed no added noise. Noise cannot improve an already lower SNR; inspect the preview and adjust target SNR if needed."
        )
    return PreparedDataset(
        str(source),
        str(output),
        str(profile_json),
        counts[0],
        counts[1] if len(counts) > 1 else 0,
        float(sigma_rel),
        preview_images[0],
        str(stats_path),
        preview_images,
        [float(row["snr_before"]) for row in preview_rows],
        preview_examples,
    )


def _plot_matching_preview(
    clean,
    noisy,
    target,
    options,
    rows,
    destination,
    example_id=None,
    preview_only=False,
    reference_label="Target reference",
    target_examples=None,
    example_label=None,
):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, Rectangle

    example = (
        rows[0]
        if example_id is None
        else next((row for row in rows if row["id"] == example_id), None)
    )
    if example is None:
        raise ValueError("The plotted GT example has no matching noise statistics.")
    if target_examples is None:
        target_examples = [
            {
                "image": target,
                "stats": {
                    "target_video": reference_label,
                    "target_snr": _crop_snr_stats(target, options)["snr"],
                    "is_reference": True,
                },
            }
        ]
    gallery = _select_target_gallery_examples(target_examples)
    figure = Figure(figsize=(14, 8))
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(
        2,
        4,
        left=0.07,
        right=0.985,
        top=0.86,
        bottom=0.11,
        wspace=0.32,
        hspace=0.68,
    )
    target_limits = np.percentile(
        np.concatenate([item["image"].ravel() for item in target_examples]), [1, 99]
    )
    gt_limits = np.percentile(np.concatenate([clean.ravel(), noisy.ravel()]), [1, 99])
    for index, item in enumerate(gallery):
        stats = item["stats"]
        axis = figure.add_subplot(grid[0, index], label=f"target-{index}")
        axis.imshow(
            item["image"], cmap="gray", vmin=target_limits[0], vmax=target_limits[1]
        )
        axis.set_box_aspect(1)
        rank_label = (
            "Least noisy"
            if index == 0 and len(gallery) > 1
            else "Noisiest"
            if index == len(gallery) - 1
            else f"~{(33, 66)[index - 1] if len(gallery) == 4 else 50}% noise rank"
        )
        source = Path(stats.get("source_video", stats["target_video"])).stem
        source = source if len(source) <= 25 else "..." + source[-22:]
        if "source_roi_index" in stats:
            source += f" / ROI {int(stats['source_roi_index']) + 1}"
        frame = f" / f{stats['target_frame']}" if "target_frame" in stats else ""
        axis.set_title(
            f"{rank_label} | SNR {stats['target_snr']:.2f}\n{source}{frame}",
            fontsize=10,
        )
        if stats.get("is_reference", False):
            center = ((target.shape[1] - 1) / 2, (target.shape[0] - 1) / 2)
            for radius, color in (
                (options.signal_radius_px, "orange"),
                (options.background_inner_radius_px, "cyan"),
                (options.background_outer_radius_px, "lime"),
            ):
                if radius:
                    axis.add_patch(
                        Circle(
                            center, radius, fill=False, edgecolor=color, linewidth=0.8
                        )
                    )
            axis.add_patch(
                Rectangle(
                    (0, 0),
                    1,
                    1,
                    transform=axis.transAxes,
                    fill=False,
                    edgecolor="#D55E00",
                    linewidth=2,
                    clip_on=False,
                )
            )
        axis.set_axis_off()
    before_axis = figure.add_subplot(grid[1, 0], label="raw-gt")
    before_axis.imshow(clean, cmap="gray", vmin=gt_limits[0], vmax=gt_limits[1])
    before_axis.set_title(
        f"1. Raw GT\nOriginal SNR {example['snr_before']:.2f}", fontsize=11
    )
    before_axis.set_axis_off()
    snr_axis = figure.add_subplot(grid[1, 1], label="snr-comparison")
    snr_axis.set_box_aspect(1)
    snr_axis.set_title(
        "2. SNR comparison\nDots = examples; line = min-max", fontsize=10
    )
    target_snrs = [item["stats"]["target_snr"] for item in target_examples]
    raw_snrs = [row["snr_before"] for row in rows]
    for y, values, color in ((2, target_snrs, "#D55E00"), (1, raw_snrs, "#777777")):
        snr_axis.plot(
            [min(values), max(values)], [y, y], color=color, alpha=0.4, linewidth=3
        )
        snr_axis.scatter(
            values,
            y + np.linspace(-0.09, 0.09, len(values)),
            color=color,
            s=22,
            zorder=3,
        )
    snr_axis.scatter(
        [example["snr_before"]],
        [1],
        facecolors="none",
        edgecolors="#0072B2",
        s=65,
        zorder=4,
    )
    snr_axis.scatter([example["snr_after_scale"]], [0], color="#0072B2", s=40, zorder=4)
    if example["target_snr"] > 0:
        snr_axis.axvline(
            example["target_snr"], color="#0072B2", linestyle="--", linewidth=1
        )
    snr_axis.set_yticks(
        [0, 1, 2],
        ["Noised GT", f"Raw GT ({len(rows)})", f"Targets ({len(target_examples)})"],
        fontsize=8,
    )
    snr_axis.set_ylim(-0.5, 2.5)
    snr_axis.set_xlim(
        0,
        max(
            [
                *target_snrs,
                *raw_snrs,
                example["snr_after_scale"],
                example["target_snr"],
                1,
            ]
        )
        * 1.08,
    )
    snr_axis.set_xlabel("SNR  |  dashed = requested", fontsize=9)
    snr_axis.tick_params(axis="x", labelsize=8)
    snr_axis.ticklabel_format(axis="x", style="plain", useOffset=False)
    snr_axis.spines[["top", "right"]].set_visible(False)
    after_axis = figure.add_subplot(grid[1, 2], label="noised-gt")
    after_axis.imshow(noisy, cmap="gray", vmin=gt_limits[0], vmax=gt_limits[1])
    after_axis.set_title(
        f"3. Noise-added GT\nAchieved SNR {example['snr_after_scale']:.2f}",
        fontsize=11,
        color="#0072B2",
        fontweight="bold",
    )
    after_axis.add_patch(
        Rectangle(
            (0, 0),
            1,
            1,
            transform=after_axis.transAxes,
            fill=False,
            edgecolor="#0072B2",
            linewidth=2,
            clip_on=False,
        )
    )
    after_axis.set_axis_off()
    axis = figure.add_subplot(grid[1, 3], label="added-noise")
    sigma = float(example["actual_sigma"])
    added_noise = (
        noisy - clean - float(example["bg_offset"])
        if sigma >= 1e-12
        else np.zeros_like(clean)
    )
    limit = max(3 * sigma, 1e-6)
    axis.imshow(added_noise, cmap="coolwarm", vmin=-limit, vmax=limit)
    axis.set_title(
        f"4. Added Gaussian: sigma {sigma:.3g}\nCorrelation sigma {options.smooth_sigma:g} px",
        fontsize=10,
    )
    if sigma < 1e-12:
        message = (
            "No added noise:\nGT already has lower SNR\nthan the requested target."
            if example["target_snr"] > 0
            and example["snr_before"] <= example["target_snr"]
            else "No added noise requested."
        )
        axis.text(0.5, 0.5, message, transform=axis.transAxes, ha="center", va="center")
    axis.set_axis_off()
    figure.suptitle(
        "Adaptive noise preview | " + (example_label or f"GT image {example_id}"),
        fontsize=13,
        y=0.985,
    )
    figure.text(
        0.07,
        0.935,
        f"Target noise range: {len(gallery)} of {len(target_examples)} ROIs | less to more noise | orange border = matching reference",
        fontsize=11,
    )
    figure.text(
        0.07,
        0.025,
        "Targets share contrast; raw/noised GT share contrast. "
        + (
            "GT range: preview examples only."
            if preview_only
            else "GT range: prepared train/test images."
        )
        + f" Baseline shift: {example['bg_offset']:.3g}.",
        fontsize=9,
    )
    figure.savefig(destination, dpi=120)
