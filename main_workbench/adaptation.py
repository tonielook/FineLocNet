"""Sampled training previews and process-isolated full preparation."""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import tifffile

from .inference import CheckpointConfig, run_worker, tensorboard_command
from .project import Project
from .roi import ROI_SIZE, Roi
from .noise import NoiseOptions, gt_preview_label, select_gt_preview

PREVIEW_EXAMPLES = 6


def stage_targets(results, destination, progress=print):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("Use a new target staging directory.")
    entries = []
    for result in results:
        metadata = result.load_meta()
        roi_values = (
            metadata.get("manual_rois", [])
            if metadata.get("manual_rois_used")
            else metadata.get("rois", [])
        )
        if not roi_values:
            raise ValueError(
                f"{result.stem}: detect, review, and save object ROIs before noise matching."
            )
        rois = [Roi.from_dict(value) for value in roi_values]
        stack = result.read_stack()
        if any(
            roi.size != ROI_SIZE
            or roi.x0 < 0
            or roi.y0 < 0
            or roi.x0 + roi.size > stack.shape[2]
            or roi.y0 + roi.size > stack.shape[1]
            for roi in rois
        ):
            raise ValueError(
                f"{result.stem}: every ROI must be an in-frame 176 x 176 box."
            )
        stat = result.video_path.stat()
        entries.append(
            (
                result,
                rois,
                {
                    "video": str(result.video_path.resolve()),
                    "size_bytes": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "dna_channel_index": result.modality.dna_channel,
                    "dna_channel_name": result.modality.dna_channel_name,
                    "rois": [roi.to_dict() for roi in rois],
                },
            )
        )
    if not entries:
        raise ValueError("Select at least one target video.")
    destination.mkdir(parents=True)
    staged = []
    for index, (result, rois, provenance) in enumerate(entries):
        stack = result.read_stack()
        for roi in rois:
            crop = np.ascontiguousarray(
                stack[:, roi.y0 : roi.y0 + ROI_SIZE, roi.x0 : roi.x0 + ROI_SIZE]
            )
            name = f"target_{index:03d}_roi_{roi.index:03d}.tif"
            path = destination / name
            tifffile.imwrite(
                path, crop, imagej=True, metadata={"axes": "TYX", "frames": len(crop)}
            )
            staged.append(
                {
                    "staged_tiff": name,
                    "roi_index": roi.index,
                    "shape": list(crop.shape),
                    "source": provenance,
                }
            )
            progress(f"Staged {result.stem}, ROI {roi.index + 1} ({len(crop)} frames).")
    fingerprint = hashlib.sha256(
        json.dumps([entry[2] for entry in entries], sort_keys=True).encode()
    ).hexdigest()
    (destination / "manifest.json").write_text(
        json.dumps(
            {
                "channel_policy": "reviewed_DNA_channel_ROIs_only",
                "fingerprint": fingerprint,
                "staged_rois": staged,
            },
            indent=2,
        )
    )
    return destination


def validate_source_dataset(source, configuration):
    from .runtime.runner import TrainingImages, image_files

    source = Path(source).expanduser().resolve()
    counts = {}
    for split in ("data_train", "data_test"):
        folder = source / split
        identifiers = [int(path.stem[2:]) for path in image_files(folder)]
        if not identifiers:
            raise ValueError(f"No labelled GT images found in {folder}.")
        dataset = TrainingImages(folder, identifiers, configuration)
        dataset[0]
        counts[split] = len(identifiers)
    if not any(
        identifier % 10 == 1
        for identifier in [
            int(path.stem[2:]) for path in image_files(source / "data_train")
        ]
    ):
        raise ValueError("GT training data needs validation image IDs (ID % 10 == 1).")
    if not any(
        identifier % 10 != 1
        for identifier in [
            int(path.stem[2:]) for path in image_files(source / "data_train")
        ]
    ):
        raise ValueError(
            "GT training data needs training image IDs as well as validation IDs."
        )
    return source, counts


def _plot_gt_preview(source, destination, image_path=None, options=None, example=None):
    import scipy.io as sio
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from .runtime.runner import image_files, read_labels
    from .noise import _crop_snr_stats

    folder = source / "data_train"
    path = image_path if image_path is not None else image_files(folder)[0]
    identifier = int(path.stem[2:])
    clean = folder / "clean" / path.name
    if not clean.is_file():
        clean = folder / "clean" / f"I{identifier}.mat"
    figure = Figure(figsize=(10, 5))
    FigureCanvasAgg(figure)
    images = (sio.loadmat(clean)["I0"], sio.loadmat(path)["g"])
    limits = np.percentile(np.concatenate([image.ravel() for image in images]), [1, 99])
    labels = read_labels(folder)[identifier][0]
    for index, (image, title) in enumerate(
        zip(images, ("Measured GT reference", "Direct training input")), start=1
    ):
        axis = figure.add_subplot(1, 2, index)
        axis.imshow(image, cmap="gray", vmin=limits[0], vmax=limits[1])
        axis.scatter(labels[:, 0], labels[:, 1], marker="+", color="red")
        axis.set_title(f"{title} | image {identifier}")
        axis.set_axis_off()
    figure.suptitle(
        "GT + original labels, no added noise | fresh random network weights"
        + (f"\n{gt_preview_label(example)}" if example is not None else "")
    )
    figure.tight_layout()
    figure.savefig(destination, dpi=120)
    return float(_crop_snr_stats(images[0], options)["snr"])


def _automatic_run_directory(source, preset, target_snr):
    suffix = (
        "direct_GT"
        if preset == "direct_gt"
        else "no_added_noise"
        if target_snr is None
        else f"SNR{target_snr:.3f}"
    )
    run = source.parent / (
        f"{source.name}_FineLocNet_{suffix}_"
        f"{datetime.now():%Y%m%d-%H%M%S}_{uuid4().hex[:6]}"
    )
    run.mkdir()
    return run


def prepare_data(
    project,
    videos,
    source,
    run_directory,
    preset="direct_gt",
    progress=print,
    noise_options=None,
    preview_only=True,
    auto_output=False,
):
    from .noise import (
        _collect_target_roi_examples,
        _select_snr_reference,
        prepare_noised_dataset,
        profile_target_noise,
    )

    run_directory = Path(run_directory)
    if preset not in ("direct_gt", "bead_noise"):
        raise ValueError(
            "Choose direct GT training or correlated-Gaussian noise matching."
        )
    configuration = CheckpointConfig.from_checkpoint()
    configuration.input_normalization = None
    source, counts = validate_source_dataset(source, configuration)
    if run_directory.exists() and any(
        path.name not in ("request.json", "prepare.log")
        for path in run_directory.iterdir()
    ):
        raise FileExistsError("Choose a new training-preparation directory.")
    if run_directory.resolve().is_relative_to(source):
        raise ValueError(
            "The adaptive run must be outside the source training dataset."
        )
    run_directory.mkdir(parents=True, exist_ok=True)
    profile_json = None
    preview_noise_added_count = None
    target_snr = None
    options = NoiseOptions(**noise_options) if noise_options else NoiseOptions()
    options.validate()
    if preset == "direct_gt":
        dataset = source
        if auto_output:
            run_directory = _automatic_run_directory(source, preset, None)
        preview_images = []
        original_snrs = []
        preview_examples = select_gt_preview(source, PREVIEW_EXAMPLES, progress)
        for index, example in enumerate(preview_examples):
            path = source / "data_train" / "noise" / f"im{example['id']}.mat"
            preview = run_directory / f"gt_preview_{path.stem}.png"
            original_snrs.append(
                _plot_gt_preview(
                    source, preview, image_path=path, options=options, example=example
                )
            )
            preview_images.append(str(preview))
            progress(f"Rendered GT preview example {index + 1} (image {path.stem}).")
        preview = Path(preview_images[0])
        dataset_ready = True
    else:
        if project is None:
            raise ValueError("Choose a target TIFF folder before noise matching.")
        for video in videos:
            project.videos[str(Path(video).resolve())].validate()
        targets = stage_targets(
            [project.result(video) for video in videos],
            run_directory / "targets",
            progress,
        )
        examples = _collect_target_roi_examples(
            targets, progress=progress, options=options
        )
        reference = _select_snr_reference(examples)
        if options.noise_scale > 0:
            target_snr = (
                options.target_snr or reference["stats"]["target_snr"]
            ) / options.noise_scale
            if not math.isfinite(target_snr) or target_snr <= 0:
                raise ValueError(
                    "The effective target SNR must be positive and finite."
                )
        if auto_output:
            run_directory = _automatic_run_directory(source, preset, target_snr)
            targets = Path(shutil.move(str(targets), str(run_directory / "targets")))
            for example in examples:
                example["stats"]["target_video_path"] = str(
                    targets / example["stats"]["target_video"]
                )
        profile = profile_target_noise(
            targets,
            run_directory / "noise_profile",
            progress=progress,
            options=options,
            examples=examples,
        )
        profile_json = profile.profile_json
        output = run_directory / ("preview_samples" if preview_only else "dataset")
        prepared = prepare_noised_dataset(
            source,
            output,
            profile.profile_json,
            options=options,
            progress=progress,
            preview_count=PREVIEW_EXAMPLES if preview_only else None,
        )
        dataset = None if preview_only else output
        dataset_ready = not preview_only
        preview = Path(prepared.preview_plot)
        preview_images = prepared.preview_images
        original_snrs = prepared.preview_original_snr
        preview_examples = prepared.preview_examples
        if preview_only:
            preview_noise_added_count = sum(
                row["actual_sigma"] >= 1e-12
                for row in json.loads(Path(prepared.stats_json).read_text())
            )
    manifest = {
        "preset": preset,
        "run_directory": str(run_directory.resolve()),
        "target_snr": target_snr,
        "dataset": str(dataset) if dataset is not None else None,
        "dataset_ready": dataset_ready,
        "configuration": configuration.to_dict(),
        "source_dataset": str(source),
        "target_videos": list(videos),
        "noise_profile": profile_json,
        "noise_options": asdict(options) if preset == "bead_noise" else None,
        "initialization": "from_scratch",
        "source_counts": counts,
        "preview": str(preview),
        "preview_images": preview_images,
        "preview_original_snr": original_snrs,
        "preview_examples": preview_examples,
        "preview_n_examples": len(preview_images),
        "preview_noise_added_count": preview_noise_added_count,
    }
    (run_directory / "prepared.json").write_text(json.dumps(manifest, indent=2))
    progress(f"Training run: {run_directory}")
    if preset == "bead_noise" and preview_only:
        progress(
            f"Preview ready: {len(preview_images)} GT examples only. "
            f"The full {counts['data_train']} training/validation and "
            f"{counts['data_test']} test images have NOT been prepared. "
            "Review the examples; full preparation starts only when you choose Train."
        )
    else:
        progress(
            f"Training data ready: {counts['data_train']} training/validation and "
            f"{counts['data_test']} held-out test images. Training starts with random weights."
        )
    return manifest


def prepare_in_subprocess(
    project,
    videos,
    source,
    run_directory,
    preset="direct_gt",
    progress=print,
    noise_options=None,
    preview_only=True,
    auto_output=False,
):
    run_directory = Path(run_directory)
    if run_directory.resolve().is_relative_to(Path(source).resolve()):
        raise ValueError("The training run must be outside the source GT dataset.")
    run_directory.mkdir(parents=True, exist_ok=False)
    request_path = run_directory / "request.json"
    request_path.write_text(
        json.dumps(
            {
                "project": str(project.root) if project is not None else None,
                "videos": list(videos),
                "source": str(source),
                "run_directory": str(run_directory),
                "preset": preset,
                "noise_options": noise_options,
                "preview_only": preview_only,
                "auto_output": auto_output,
            },
            indent=2,
        )
    )
    command = [
        sys.executable,
        "-u",
        "-m",
        "main_workbench.adaptation",
        str(request_path),
    ]
    _run_preparation(command, run_directory / "prepare.log", progress)
    if auto_output:
        result_path = run_directory / "preview_result.json"
        actual_run = Path(
            json.loads(result_path.read_text())["run_directory"]
        ).resolve()
        source_path = Path(source).resolve()
        if actual_run.parent != source_path.parent or not actual_run.name.startswith(
            source_path.name + "_FineLocNet_"
        ):
            raise ValueError(
                "The automatic output must be a new sibling of the GT folder."
            )
        if not (actual_run / "prepared.json").is_file():
            raise RuntimeError("Automatic preview did not produce its manifest.")
        saved_request = json.loads(request_path.read_text())
        saved_request["run_directory"] = str(actual_run)
        (actual_run / "request.json").write_text(json.dumps(saved_request, indent=2))
        shutil.copy2(run_directory / "prepare.log", actual_run / "prepare.log")
        for path in (result_path, request_path, run_directory / "prepare.log"):
            path.unlink()
        run_directory.rmdir()
        return actual_run
    prepared_path = run_directory / "prepared.json"
    if not prepared_path.is_file():
        raise RuntimeError("Training preview did not produce its manifest.")
    return run_directory


def _run_preparation(command, log_path, progress):
    with log_path.open("w") as log:
        with subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=dict(os.environ, MPLBACKEND="Agg"),
        ) as child:
            if child.stdout is None:
                raise RuntimeError("The adaptive worker did not expose its output.")
            diagnostics = []
            for line in child.stdout:
                log.write(line)
                log.flush()
                diagnostics.append(line.rstrip())
                diagnostics = diagnostics[-30:]
                progress(line.rstrip())
            code = child.wait()
    if code != 0:
        raise RuntimeError(
            f"Training-data preparation failed (exit {code}).\n"
            + "\n".join(diagnostics)
        )


def complete_preparation(run_directory, progress=print):
    from .noise import prepare_noised_dataset

    run_directory = Path(run_directory)
    manifest_path = run_directory / "prepared.json"
    prepared = json.loads(manifest_path.read_text())
    if prepared.get("dataset_ready", True):
        return prepared
    if prepared["preset"] != "bead_noise":
        raise ValueError("Only an adaptive-noise preview needs full preparation.")
    source, counts = validate_source_dataset(
        prepared["source_dataset"], CheckpointConfig(**prepared["configuration"])
    )
    dataset = run_directory / "dataset"
    if dataset.exists():
        raise FileExistsError(
            "Full preparation output already exists. "
            "Create a new preview/run rather than overwriting an interrupted dataset."
        )
    options = NoiseOptions(**prepared["noise_options"])
    options.validate()
    progress(
        f"Preparing ALL {counts['data_train']} training/validation and "
        f"{counts['data_test']} test images using the reviewed preview's saved noise profile."
    )
    prepare_noised_dataset(
        source, dataset, prepared["noise_profile"], options=options, progress=progress
    )
    validate_source_dataset(dataset, CheckpointConfig(**prepared["configuration"]))
    prepared.update(dataset=str(dataset), dataset_ready=True)
    temporary = manifest_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(prepared, indent=2))
    temporary.replace(manifest_path)
    progress(
        "Full training dataset is ready; starting a new network with random weights."
    )
    return prepared


def training_model_directory(run_directory):
    run_directory = Path(run_directory)
    manifest = json.loads((run_directory / "prepared.json").read_text())
    name = manifest.get("model_directory", "model")
    if (
        not isinstance(name, str)
        or not name
        or Path(name).name != name
        or name in (".", "..")
    ):
        raise ValueError(
            "The training model directory must be a direct child of its run."
        )
    return run_directory / name


def training_checkpoint(run_directory):
    directory = training_model_directory(run_directory)
    best = directory / "ckpt_best_loss"
    return (
        best
        if best.is_file() or directory.name != "model"
        else directory / "checkpoint.pt"
    )


def train_prepared(
    run_directory,
    gpu_number,
    epochs=200,
    batch_size=48,
    learning_rate=0.0002,
    progress=print,
    early_stop_patience=20,
):
    run_directory = Path(run_directory)
    prepared = json.loads((run_directory / "prepared.json").read_text())
    if prepared["preset"] not in ("direct_gt", "bead_noise"):
        raise ValueError("This training preparation is not supported.")
    previous = training_model_directory(run_directory)
    if prepared.get("model_directory") is not None or any(
        (previous / name).exists()
        for name in ("training.csv", "checkpoint.pt", "ckpt_best_loss", "ckpt_latest")
    ):
        raise FileExistsError(
            "This run already has training output. Prepare a new preview; previous models are preserved."
        )
    model_name = f"{datetime.now():%Y%m%d-%H%M%S}_FineLocNet_{uuid4().hex[:6]}"
    model_directory = run_directory / model_name
    progress(
        "TensorBoard monitor command:\n"
        + tensorboard_command(model_directory / "tensorboard")
    )
    progress(
        "Open http://127.0.0.1:6006 in a browser. Start the monitor now; "
        "curves appear when training begins after any full-data preparation."
    )
    if not prepared.get("dataset_ready", True):
        command = [
            sys.executable,
            "-u",
            "-m",
            "main_workbench.adaptation",
            str(run_directory),
            "--complete",
        ]
        _run_preparation(command, run_directory / "prepare_full.log", progress)
        prepared = json.loads((run_directory / "prepared.json").read_text())
        if not prepared.get("dataset_ready") or not prepared["dataset"]:
            raise RuntimeError(
                "Full preparation did not produce a ready training dataset."
            )
    validate_source_dataset(
        prepared["dataset"], CheckpointConfig(**prepared["configuration"])
    )
    configuration = run_directory / "training_config.json"
    configuration.write_text(json.dumps(prepared["configuration"], indent=2))
    prepared["model_directory"] = model_name
    (run_directory / "prepared.json").write_text(json.dumps(prepared, indent=2))
    arguments = [
        "train",
        "--configuration",
        str(configuration),
        "--data",
        prepared["dataset"],
        "--output",
        str(model_directory),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--learning-rate",
        str(learning_rate),
        "--early-stop-patience",
        str(early_stop_patience),
    ]
    run_worker(
        arguments,
        gpu_number=gpu_number,
        progress=progress,
        log_path=run_directory / "training.log",
    )
    checkpoint = training_checkpoint(run_directory)
    CheckpointConfig.from_checkpoint(checkpoint)
    metadata = json.loads(checkpoint.with_suffix(".json").read_text())
    if (
        metadata.get("training_complete") is not True
        or metadata.get("evaluation_complete") is not True
    ):
        raise RuntimeError(
            "Training did not produce a completed model with held-out test evaluation."
        )
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument(
        "--complete",
        action="store_true",
        help="Prepare the full dataset from an already reviewed preview run.",
    )
    arguments = parser.parse_args()
    if arguments.complete:
        complete_preparation(arguments.request)
        return
    request = json.loads(arguments.request.read_text())
    project_path = request.pop("project")
    project = Project(project_path) if project_path is not None else None
    manifest = prepare_data(project=project, **request)
    if request.get("auto_output"):
        (Path(request["run_directory"]) / "preview_result.json").write_text(
            json.dumps({"run_directory": manifest["run_directory"]})
        )


if __name__ == "__main__":
    main()
