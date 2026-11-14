"""Checkpoint configuration and an isolated, single-GPU inference entry point."""

import json
import hashlib
import os
import shlex
import subprocess
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Callable


MODEL_DIR = Path(__file__).resolve().parent / "models"
BUNDLED_CHECKPOINT = MODEL_DIR / "gpp_finelocnet.pt"


def tensorboard_command(log_directory):
    arguments = [
        sys.executable,
        "-m",
        "tensorboard.main",
        "--logdir",
        str(Path(log_directory).resolve()),
        "--host",
        "127.0.0.1",
        "--port",
        "6006",
    ]
    return (
        subprocess.list2cmdline(arguments) if os.name == "nt" else shlex.join(arguments)
    )


@dataclass
class CheckpointConfig:
    checkpoint_path: str
    H: int = 176
    W: int = 176
    zmin: int = -30
    zmax: int = 30
    clear_dist: int = 1
    D: int = 60
    scaling_factor: int = 800
    upsampling_factor: int = 1
    model_use: str = "FineLocNet"
    weight: str = "1000_100"
    extra_loss: str = "mse3d_offset"
    klnc_a: float = 1000.0
    absolute_coords: bool = True
    postpro: bool = True
    postpro_thresh: float = 0.0
    postpro_radius: int = 6
    postpro_z_radius: int = 6
    postpro_edge_width: int = 1
    postpro_rel_thresh: float = 0.05
    input_normalization: dict | None = None

    def __post_init__(self):
        if self.model_use == "LocNetSubPixel":
            self.model_use = "FineLocNet"

    @classmethod
    def from_checkpoint(cls, checkpoint_path=BUNDLED_CHECKPOINT):
        path = Path(checkpoint_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        config_path = path.with_suffix(".json")
        legacy_setup = not config_path.is_file() and path.name.startswith("ckpt_")
        if legacy_setup:
            config_path = path.parent / "setup_params.json"
        if not config_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint configuration is required beside its weights: {config_path}"
            )
        with config_path.open() as handle:
            manifest = json.load(handle)
        if not isinstance(manifest, dict):
            raise ValueError("Checkpoint configuration must be a JSON object.")
        expected_digest = manifest.get("weight_sha256")
        if expected_digest is not None:
            actual_digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual_digest != expected_digest:
                raise ValueError(
                    f"Checkpoint checksum does not match its configuration: {path.name}"
                )
        allowed = {field.name for field in fields(cls)} - {"checkpoint_path"}
        if legacy_setup:
            architecture_keys = (
                "H",
                "W",
                "zmin",
                "zmax",
                "clear_dist",
                "D",
                "scaling_factor",
                "upsampling_factor",
                "model_use",
                "weight",
                "extra_loss",
                "klnc_a",
                "absolute_coords",
            )
            missing = [key for key in architecture_keys if manifest.get(key) is None]
            if missing:
                raise ValueError(f"Legacy setup is missing model settings: {missing}")
            # Training-time postprocessing is disabled; retain the original viewer's inference defaults.
            settings = {key: manifest[key] for key in architecture_keys}
            if "input_normalization" in manifest:
                settings["input_normalization"] = manifest["input_normalization"]
        else:
            settings = manifest.get("configuration", manifest)
        if not isinstance(settings, dict):
            raise ValueError("Model settings must be a JSON object.")
        unknown = set(settings) - allowed
        if unknown:
            raise ValueError(f"Unknown model settings: {sorted(unknown)}")
        config = cls(checkpoint_path=str(path), **settings)
        config.validate()
        return config

    def validate(self):
        if (self.H, self.W, self.D, self.upsampling_factor) != (176, 176, 60, 1):
            raise ValueError(
                "This workbench requires a 176 x 176, D=60 FineLocNet model."
            )
        if self.model_use != "FineLocNet" or not self.absolute_coords:
            raise ValueError(
                "Only absolute-coordinate FineLocNet subpixel models are supported."
            )
        if self.extra_loss != "mse3d_offset" or self.weight != "1000_100":
            raise ValueError(
                "The supported training objective is MSE3D (1000) + offset (100)."
            )
        if not self.postpro:
            raise ValueError("FineLocNet inference requires cluster postprocessing.")
        if min(self.postpro_radius, self.postpro_z_radius, self.postpro_edge_width) < 0:
            raise ValueError("Postprocessing radii and edge width cannot be negative.")
        if self.postpro_thresh < 0 or not 0 <= self.postpro_rel_thresh <= 1:
            raise ValueError("Postprocessing thresholds are out of range.")
        if self.input_normalization is not None:
            import math

            statistics = self.input_normalization
            if statistics.get("mode") != "shared_folder":
                raise ValueError("Adaptive normalization must use shared_folder mode.")
            if not all(
                math.isfinite(float(statistics[key])) for key in ("mean", "std")
            ):
                raise ValueError("Adaptive normalization statistics must be finite.")
            if float(statistics["std"]) <= 0:
                raise ValueError(
                    "Adaptive normalization standard deviation must be positive."
                )

    def to_dict(self):
        return asdict(self)


def run_worker(
    arguments: list[str],
    gpu_number: str = "0",
    progress: Callable[[str], None] | None = None,
    log_path: Path | None = None,
):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_number), MPLBACKEND="Agg")
    command = [sys.executable, "-u", "-m", "main_workbench.runtime.runner", *arguments]
    log_handle = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = log_path.open("w")
    try:
        with subprocess.Popen(
            command,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        ) as process:
            if process.stdout is None:
                raise RuntimeError("The model worker did not expose its output stream.")
            diagnostics = []
            for line in process.stdout:
                if log_handle is not None:
                    log_handle.write(line)
                    log_handle.flush()
                diagnostics.append(line.rstrip())
                diagnostics = diagnostics[-30:]
                if progress is not None:
                    progress(line.rstrip())
            code = process.wait()
        if code != 0:
            raise RuntimeError(
                f"Model worker failed (exit {code}).\n" + "\n".join(diagnostics)
            )
    finally:
        if log_handle is not None:
            log_handle.close()


def run_inference(
    data_test_dir, cfg, out_loc_path, gpu_number="0", progress=None, log_path=None
):
    cfg.validate()
    destination = Path(out_loc_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    config_path = destination.parent / "inference_config.json"
    config_path.write_text(json.dumps(cfg.to_dict(), indent=2))
    run_worker(
        [
            "infer",
            "--configuration",
            str(config_path),
            "--data",
            str(Path(data_test_dir)),
            "--output",
            str(destination),
        ],
        gpu_number=gpu_number,
        progress=progress,
        log_path=Path(log_path) if log_path is not None else None,
    )
    if not destination.is_file():
        raise RuntimeError(
            "Inference completed without producing its coordinate table."
        )
    return destination
