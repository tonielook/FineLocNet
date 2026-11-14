"""GPU workers invoked through the same interpreter as FineLocNet Workbench."""

import argparse
import csv
import hashlib
import json
import math
import os
import pickle
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import DataLoader, Dataset

from ..inference import CheckpointConfig, tensorboard_command
from .evaluation import evaluate_predictions
from .loss import MSE3D, SubPixelOffsetLoss
from .model import FineLocNet
from .postprocess import FineLocNetPostprocess
from .targets import batch_xyz_to_boolean_grid_with_offsets


def require_gpu():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "NVIDIA CUDA is required for localization/training. "
            "Check the driver and install the documented CUDA 11.8 PyTorch build."
        )
    return torch.device("cuda:0")


def model_options(config, device):
    return SimpleNamespace(
        **asdict(config),
        device=device,
        pixel_size_axial=(config.zmax - config.zmin + 1 + 2 * config.clear_dist)
        / config.D,
        postpro_params={
            "thresh": config.postpro_thresh,
            "radius": config.postpro_radius,
            "z_radius": config.postpro_z_radius,
            "edge_width": config.postpro_edge_width,
            "rel_thresh": config.postpro_rel_thresh,
        },
    )


def load_model(config, device):
    # Original checkpoints include NumPy epoch/loss scalars alongside model tensors.
    scalar_types = [
        np.core.multiarray.scalar,
        np.dtype,
        type(np.dtype(np.float64)),
        type(np.dtype(np.int64)),
    ]
    scalar_types = [
        item
        for item in scalar_types
        if item not in torch.serialization.get_safe_globals()
    ]
    try:
        with torch.serialization.safe_globals(scalar_types):
            weights = torch.load(
                config.checkpoint_path, map_location="cpu", weights_only=True
            )
    except pickle.UnpicklingError as error:
        raise ValueError(
            "Checkpoint contains unsupported Python objects. Use a tensor-only "
            "state dictionary or a standard FineLocNet training checkpoint; "
            "unrestricted pickle loading is not supported."
        ) from error
    if not isinstance(weights, dict):
        raise ValueError("A FineLocNet checkpoint must contain a state dictionary.")
    state = weights.get("model", weights)
    if not isinstance(state, dict) or not state:
        raise ValueError("The checkpoint's model state is missing.")
    if not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("The model state must contain tensors only.")
    prefixed = [key.startswith("module.") for key in state]
    if any(prefixed) and not all(prefixed):
        raise ValueError("Inconsistent distributed prefixes in checkpoint keys.")
    if all(prefixed):
        state = {key[7:]: value for key, value in state.items()}
    model = FineLocNet(model_options(config, device))
    model.load_state_dict(state, strict=True)
    return model.to(device)


def read_image(path, key, config):
    values = np.asarray(sio.loadmat(path)[key], dtype=np.float32)
    if values.shape != (config.H, config.W) or not np.isfinite(values).all():
        raise ValueError(f"Expected a finite {config.H} x {config.W} image in {path}.")
    return torch.from_numpy(np.ascontiguousarray(values)).unsqueeze(0)


def image_files(folder):
    files = list((Path(folder) / "noise").glob("im*.mat"))
    if not files:
        raise FileNotFoundError(f"No noise/imN.mat images found in {folder}.")
    for path in files:
        if not path.stem[2:].isdigit() or int(path.stem[2:]) < 1:
            raise ValueError(
                f"Image filename must be imN.mat with positive integer N: {path.name}"
            )
    return sorted(files, key=lambda path: int(path.stem[2:]))


def infer(config, data, destination):
    device = require_gpu()
    model = load_model(config, device).eval()
    postprocess = FineLocNetPostprocess(model_options(config, device))
    files = image_files(data)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        dir=destination.parent,
        prefix=".localizations-",
        suffix=".csv",
        delete=False,
        newline="",
    ) as temporary:
        temporary_path = Path(temporary.name)
        try:
            writer = csv.writer(temporary)
            writer.writerow(["frame", "x", "y", "z", "intensity"])
            with torch.no_grad():
                for index, path in enumerate(files):
                    image = read_image(path, "g", config).unsqueeze(0).to(device)
                    intensity, offset = model(image)
                    coordinates, confidence, _ = postprocess(intensity, offset)
                    if coordinates is not None:
                        identifier = int(path.stem[2:])
                        for xyz, value in zip(coordinates, confidence):
                            writer.writerow([identifier, *xyz.tolist(), float(value)])
                    if index == 0 or (index + 1) % 10 == 0 or index + 1 == len(files):
                        print(
                            f"Localized ROI frame {index + 1}/{len(files)}", flush=True
                        )
            temporary.flush()
            os.fsync(temporary.fileno())
        except (OSError, ValueError, RuntimeError, KeyError):
            temporary_path.unlink(missing_ok=True)
            raise
    temporary_path.replace(destination)
    print(f"Coordinates saved: {destination}", flush=True)


def read_labels(folder):
    path = Path(folder) / "label.txt"
    values = np.loadtxt(path, ndmin=2)
    if values.shape[1] != 5 or not np.isfinite(values).all():
        raise ValueError(
            f"Labels must be finite rows of frame, x, y, z, intensity: {path}"
        )
    identifiers = values[:, 0]
    if (identifiers < 1).any() or not np.equal(identifiers, np.rint(identifiers)).all():
        raise ValueError(f"Label frame IDs must be positive integers: {path}")
    if (values[:, 4] <= 0).any():
        raise ValueError(f"Ground-truth intensities must be positive: {path}")
    return {
        int(identifier): values[identifiers == identifier, 1:5][None, ...]
        for identifier in np.unique(identifiers)
    }


class TrainingImages(Dataset):
    def __init__(self, folder, identifiers, config):
        self.folder = Path(folder)
        self.identifiers = list(identifiers)
        self.config = config
        self.labels = read_labels(folder)
        self.options = model_options(config, torch.device("cpu"))
        for identifier in self.identifiers:
            if identifier not in self.labels:
                raise ValueError(f"Ground truth is missing for image {identifier}.")
            for subfolder in ("noise", "clean"):
                candidates = [self.folder / subfolder / f"im{identifier}.mat"]
                if subfolder == "clean":
                    candidates.append(self.folder / subfolder / f"I{identifier}.mat")
                if not any(path.is_file() for path in candidates):
                    raise FileNotFoundError(
                        f"Missing {subfolder}/im{identifier}.mat in {self.folder}."
                    )
            labels = self.labels[identifier][0]
            if (
                (labels[:, 0] < 0).any()
                or (labels[:, 0] >= config.W).any()
                or (labels[:, 1] < 0).any()
                or (labels[:, 1] >= config.H).any()
            ):
                raise ValueError(
                    f"Ground-truth XY positions are outside image {identifier}."
                )
            z_index = (labels[:, 2] - config.zmin) / self.options.pixel_size_axial
            if (z_index < 0).any() or (z_index >= config.D).any():
                raise ValueError(
                    f"Ground-truth Z is outside the configured model range: {identifier}."
                )

    def __len__(self):
        return len(self.identifiers)

    def __getitem__(self, index):
        identifier = self.identifiers[index]
        image = read_image(
            self.folder / "noise" / f"im{identifier}.mat", "g", self.config
        )
        target, offset = batch_xyz_to_boolean_grid_with_offsets(
            self.labels[identifier], self.options
        )
        return image, target, offset


def write_model(model, config, destination, provenance):
    destination = Path(destination)
    temporary = destination.with_suffix(".tmp")
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save(state, temporary)
    temporary.replace(destination)
    configuration = asdict(config)
    configuration.pop("checkpoint_path")
    manifest = {
        "configuration": configuration,
        "weight_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        **provenance,
    }
    destination.with_suffix(".json").write_text(json.dumps(manifest, indent=2))


def evaluate(model, config, folder, output, device):
    folder = Path(folder)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    files = image_files(folder)
    labels = read_labels(folder)
    ground_truth = {}
    predictions = {}
    postprocess = FineLocNetPostprocess(model_options(config, device))
    model.eval()
    with (
        (output / "localizations.csv").open("w", newline="") as handle,
        torch.no_grad(),
    ):
        writer = csv.writer(handle)
        writer.writerow(["frame", "x", "y", "z", "intensity"])
        for index, path in enumerate(files):
            identifier = int(path.stem[2:])
            if identifier not in labels:
                raise ValueError(
                    f"Test ground truth is missing for image {identifier}."
                )
            ground_truth[identifier] = labels[identifier][0, :, :3]
            image = read_image(path, "g", config).unsqueeze(0).to(device)
            intensity, offset = model(image)
            if not torch.isfinite(intensity).all() or not torch.isfinite(offset).all():
                raise RuntimeError(f"Nonfinite test prediction in image {identifier}.")
            coordinates, confidence, _ = postprocess(intensity, offset)
            predictions[identifier] = (
                np.empty((0, 3), dtype=np.float64)
                if coordinates is None
                else np.asarray(coordinates, dtype=np.float64)
            )
            if coordinates is not None:
                for xyz, value in zip(coordinates, np.atleast_1d(confidence)):
                    writer.writerow([identifier, *xyz.tolist(), float(value)])
            if index == 0 or (index + 1) % 25 == 0 or index + 1 == len(files):
                print(f"Held-out test image {index + 1}/{len(files)}", flush=True)
    summary, per_image, matches = evaluate_predictions(ground_truth, predictions)
    for name, rows, fields in (
        ("metrics.csv", [summary], list(summary)),
        ("per_image.csv", per_image, list(per_image[0])),
        (
            "matched_errors.csv",
            matches,
            [
                "image_id",
                "gt_index",
                "prediction_index",
                "gt_x",
                "gt_y",
                "gt_z",
                "pred_x",
                "pred_y",
                "pred_z",
                "error_x",
                "error_y",
                "error_z",
            ],
        ),
    ):
        with (output / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    (output / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary


def train(
    config, data, output, epochs, batch_size, learning_rate, early_stop_patience=20
):
    if (
        epochs < 1
        or batch_size < 1
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
        or early_stop_patience < 1
    ):
        raise ValueError(
            "Epochs, batch size, learning rate and early-stop patience must be positive."
        )
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as error:
        raise RuntimeError(
            "TensorBoard is required for training. Run python -m pip install -r requirements.txt."
        ) from error
    output = Path(output)
    if any(
        (output / name).exists()
        for name in ("ckpt_best_loss", "ckpt_latest", "checkpoint.pt", "training.csv")
    ):
        raise FileExistsError(
            "Use a new training-run directory; previous models are preserved."
        )
    output.mkdir(parents=True, exist_ok=True)
    log_directory = output / "tensorboard"
    print(
        "TensorBoard monitor command:\n" + tensorboard_command(log_directory),
        flush=True,
    )
    print(
        "Open http://127.0.0.1:6006 in a browser. Leave the monitor running during training.",
        flush=True,
    )
    print(
        f"Early stopping: {early_stop_patience} epochs without validation-loss improvement "
        "greater than 1e-4. Held-out test evaluation runs automatically on the best checkpoint.",
        flush=True,
    )
    device = require_gpu()
    torch.manual_seed(0)
    np.random.seed(0)
    train_folder = Path(data) / "data_train"
    identifiers = [int(path.stem[2:]) for path in image_files(train_folder)]
    train_ids = [identifier for identifier in identifiers if identifier % 10 != 1]
    validation_ids = [identifier for identifier in identifiers if identifier % 10 == 1]
    if not train_ids or not validation_ids:
        raise ValueError(
            "Training data needs both training and validation IDs (ID % 10 == 1)."
        )
    training = DataLoader(
        TrainingImages(train_folder, train_ids, config),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(0),
    )
    validation = DataLoader(
        TrainingImages(train_folder, validation_ids, config),
        batch_size=batch_size,
        shuffle=False,
    )
    options = model_options(config, device)
    model = FineLocNet(options).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    scaler = torch.amp.GradScaler("cuda")
    kde = MSE3D(options).to(device)
    offsets = SubPixelOffsetLoss(options).to(device)
    checkpoint = output / "ckpt_best_loss"
    latest = output / "ckpt_latest"
    (output / "partition.json").write_text(
        json.dumps({"train": train_ids, "validation": validation_ids}, indent=2)
    )
    best_loss = float("inf")
    stopping_loss = float("inf")
    not_improved = 0
    stop_reason = "maximum_epochs"
    optimizer_steps = 0
    with (
        SummaryWriter(log_dir=str(log_directory)) as monitor,
        (output / "training.csv").open("w", newline="") as handle,
    ):
        monitor.add_text(
            "Training/configuration",
            json.dumps(
                {
                    "configuration": asdict(config),
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "initial_learning_rate": learning_rate,
                    "early_stop_patience": early_stop_patience,
                    "minimum_improvement": 1e-4,
                    "objective": "1000 * MSE3D + 100 * masked offset MSE",
                    "train_images": len(train_ids),
                    "validation_images": len(validation_ids),
                    "validation_partition": "image_ID % 10 == 1 within data_train",
                    "test_policy": "data_test evaluated once on ckpt_best_loss; never used for model selection",
                },
                indent=2,
            ),
        )
        history = csv.writer(handle)
        history.writerow(
            [
                "epoch",
                "train_loss",
                "validation_loss",
                "learning_rate",
                "optimizer_steps",
                "skipped_amp_steps",
                "amp_scale",
                "train_mse3d",
                "train_offset_mse",
                "validation_mse3d",
                "validation_offset_mse",
                "epochs_without_improvement",
                "epoch_seconds",
            ]
        )
        for epoch in range(1, epochs + 1):
            started = time.monotonic()
            epoch_steps = 0
            skipped_steps = 0
            phase_losses = []
            phase_components = []
            for name, loader in (("train", training), ("validation", validation)):
                model.train(name == "train")
                total = 0.0
                component_totals = np.zeros(2, dtype=np.float64)
                with torch.set_grad_enabled(name == "train"):
                    for image, target, offset in loader:
                        image, target, offset = (
                            image.to(device),
                            target.to(device),
                            offset.to(device),
                        )
                        optimizer.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda"):
                            predicted, predicted_offset = model(image)
                        kde_loss = kde(predicted.float(), target)
                        offset_loss = offsets(predicted_offset.float(), offset, target)
                        loss = 1000.0 * kde_loss + 100.0 * offset_loss
                        if not torch.isfinite(loss):
                            raise RuntimeError(
                                f"Nonfinite {name} loss at epoch {epoch}."
                            )
                        if name == "train":
                            scaler.scale(loss).backward()
                            previous_scale = scaler.get_scale()
                            scaler.step(optimizer)
                            scaler.update()
                            if scaler.get_scale() < previous_scale:
                                skipped_steps += 1
                            else:
                                epoch_steps += 1
                                optimizer_steps += 1
                        total += float(loss.detach()) * len(image)
                        component_totals += np.array(
                            [float(kde_loss.detach()), float(offset_loss.detach())]
                        ) * len(image)
                phase_losses.append(total / len(loader.dataset))
                phase_components.append(component_totals / len(loader.dataset))
            scheduler.step(phase_losses[1])
            if optimizer_steps > 0 and phase_losses[1] < stopping_loss - 1e-4:
                stopping_loss = phase_losses[1]
                not_improved = 0
            else:
                not_improved += 1
            duration = time.monotonic() - started
            history.writerow(
                [
                    epoch,
                    *phase_losses,
                    optimizer.param_groups[0]["lr"],
                    epoch_steps,
                    skipped_steps,
                    scaler.get_scale(),
                    *phase_components[0],
                    *phase_components[1],
                    not_improved,
                    duration,
                ]
            )
            handle.flush()
            for phase, total_loss, components in zip(
                ("train", "validation"), phase_losses, phase_components
            ):
                monitor.add_scalar(f"Loss/{phase}_total", total_loss, epoch)
                monitor.add_scalar(f"Loss/{phase}_mse3d", components[0], epoch)
                monitor.add_scalar(f"Loss/{phase}_offset_mse", components[1], epoch)
            for name, value in {
                "learning_rate": optimizer.param_groups[0]["lr"],
                "optimizer_steps": epoch_steps,
                "skipped_amp_steps": skipped_steps,
                "amp_scale": scaler.get_scale(),
                "epochs_without_improvement": not_improved,
                "epoch_seconds": duration,
                "validation_max_output": float(predicted.detach().max())
                / config.scaling_factor,
                "validation_output_sum_per_image": float(predicted.detach().sum())
                / len(image),
            }.items():
                monitor.add_scalar(f"Training/{name}", value, epoch)
            monitor.flush()
            print(
                f"Epoch {epoch}/{epochs}: train={phase_losses[0]:.7g}, "
                f"validation={phase_losses[1]:.7g}; optimizer updates={epoch_steps}, "
                f"AMP skips={skipped_steps}; no improvement={not_improved}/{early_stop_patience}",
                flush=True,
            )
            if epoch_steps == 0:
                print(
                    "No optimizer updates this epoch: AMP reduced its scale after "
                    "overflow. Inspect scaling or allow further epochs.",
                    flush=True,
                )
            provenance = {
                "epoch": epoch,
                "validation_loss": phase_losses[1],
                "initialization": "from_scratch",
                "training_objective": "1000 * MSE3D + 100 * masked offset MSE",
                "training_complete": False,
                "evaluation_complete": False,
                "optimizer_steps": optimizer_steps,
                "early_stop_patience": early_stop_patience,
                "minimum_improvement": 1e-4,
            }
            write_model(model, config, latest, provenance)
            if optimizer_steps > 0 and phase_losses[1] < best_loss:
                best_loss = phase_losses[1]
                write_model(model, config, checkpoint, provenance)
                print(
                    f"Saved ckpt_best_loss: epoch {epoch}, validation loss {best_loss:.7g}",
                    flush=True,
                )
            if optimizer_steps > 0 and not_improved >= early_stop_patience:
                stop_reason = "early_stopping"
                print(
                    f"Early stopping after epoch {epoch}; best validation loss {best_loss:.7g}.",
                    flush=True,
                )
                break
        if optimizer_steps == 0:
            raise RuntimeError(
                "Training produced no optimizer updates because AMP overflowed. "
                "No completed model was produced. Use a new run with more epochs "
                "or inspect input/target scaling."
            )
        for path in (checkpoint, latest):
            manifest_path = path.with_suffix(".json")
            manifest = json.loads(manifest_path.read_text())
            manifest.update(
                training_finished=True,
                completed_epochs=epoch,
                requested_epochs=epochs,
                stop_reason=stop_reason,
                optimizer_steps=optimizer_steps,
            )
            manifest_path.write_text(json.dumps(manifest, indent=2))
        best_manifest = json.loads(checkpoint.with_suffix(".json").read_text())
        print(
            f"Testing ckpt_best_loss from epoch {best_manifest['epoch']} on held-out data_test...",
            flush=True,
        )
        model.load_state_dict(
            torch.load(checkpoint, map_location=device, weights_only=True), strict=True
        )
        metrics = evaluate(
            model, config, Path(data) / "data_test", output / "test", device
        )
        for name in (
            "recall",
            "precision",
            "f1",
            "jaccard",
            "rmse_x",
            "rmse_y",
            "rmse_z",
            "rmse_3d",
        ):
            value = metrics[name]
            if value is not None:
                monitor.add_scalar("Test/" + name, value, epoch)
        monitor.add_text(
            "Test/definitions", json.dumps(metrics, indent=2, allow_nan=False), epoch
        )
        monitor.flush()
        rmse_text = ", ".join(
            f"{axis.upper()}={metrics['rmse_' + axis]:.6g}"
            if metrics["rmse_" + axis] is not None
            else f"{axis.upper()}=undefined (no matched detections)"
            for axis in ("x", "y", "z", "3d")
        )
        print(
            f"Held-out test: recall={metrics['recall']:.6f}, precision={metrics['precision']:.6f} "
            f"(mean per image); TP={metrics['true_positives']}, FP={metrics['false_positives']}, FN={metrics['false_negatives']}.\n"
            f"RMSE (model coordinate units): {rmse_text}\n"
            f"Test tables: {output / 'test'}",
            flush=True,
        )
        for path in (checkpoint, latest):
            manifest_path = path.with_suffix(".json")
            manifest = json.loads(manifest_path.read_text())
            manifest.update(
                training_complete=True,
                evaluation_complete=True,
                evaluated_checkpoint="ckpt_best_loss",
                test_metrics="test/metrics.json",
            )
            manifest_path.write_text(json.dumps(manifest, indent=2))
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="operation", required=True)
    for name in ("infer", "train"):
        command = subparsers.add_parser(name)
        command.add_argument("--configuration", type=Path, required=True)
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        if name == "train":
            command.add_argument("--epochs", type=int, default=200)
            command.add_argument("--batch-size", type=int, default=48)
            command.add_argument("--learning-rate", type=float, default=0.0002)
            command.add_argument("--early-stop-patience", type=int, default=20)
    arguments = parser.parse_args()
    config = CheckpointConfig(**json.loads(arguments.configuration.read_text()))
    config.validate()
    if arguments.operation == "infer":
        infer(config, arguments.data, arguments.output)
    else:
        train(
            config,
            arguments.data,
            arguments.output,
            arguments.epochs,
            arguments.batch_size,
            arguments.learning_rate,
            arguments.early_stop_patience,
        )


if __name__ == "__main__":
    main()
