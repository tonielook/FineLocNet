"""Input roles and automatically managed data-folder settings/results."""

import hashlib
import json
import math
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .modality import detect_tiff_modality
from .storage import DEFAULT_PIXEL_SIZE_NM, Acquisition, VideoResult


@dataclass
class VideoSettings:
    path: str
    dna_channel: int
    cell_channel: int | None
    pixel_size_nm: float | None
    frame_interval_s: float | None
    roles_confirmed: bool = False

    def validate(self):
        modality = detect_tiff_modality(self.path)
        count = len(modality.channel_names)
        if not self.roles_confirmed:
            raise ValueError(f"Confirm the channel roles for {Path(self.path).name}.")
        if not 0 <= self.dna_channel < count:
            raise ValueError("The DNA channel is outside the TIFF's channel range.")
        if self.cell_channel is not None:
            if not 0 <= self.cell_channel < count or (
                count > 1 and self.cell_channel == self.dna_channel
            ):
                raise ValueError(
                    "Object and cell roles must identify valid channels; "
                    "only single-channel videos may share the same channel."
                )
        for value, label in (
            (self.pixel_size_nm, "pixel size"),
            (self.frame_interval_s, "frame interval"),
        ):
            if value is None or not math.isfinite(value) or value <= 0:
                raise ValueError(
                    f"Enter a positive {label} for {Path(self.path).name}."
                )

    def acquisition(self):
        self.validate()
        return Acquisition(
            pixel_size_nm=self.pixel_size_nm,
            frame_interval_s=self.frame_interval_s,
            frame_interval_seconds=self.frame_interval_s,
            frame_interval_frames=1,
        )


class Project:
    FILENAME = "workbench.json"
    OUTPUT_DIRECTORY = "_finelocnet_results"
    LEGACY_OUTPUT_DIRECTORY = "_locnet_results_v2"

    def __init__(self, root, data_folder=None):
        self.root = Path(root).expanduser().resolve()
        self.data_folder = (
            Path(data_folder).expanduser().resolve()
            if data_folder is not None
            else None
        )
        if (
            self.data_folder is not None
            and self.root != self.data_folder / self.OUTPUT_DIRECTORY
        ):
            raise ValueError(
                "Data-folder results must use the dedicated output subfolder."
            )
        self.videos: dict[str, VideoSettings] = {}
        self.model_path: str | None = None
        self.registration_options: dict = {}
        self.processing_options: dict = {}
        self.postprocessing_options: dict = {}
        self.imported_videos: list[str] = []
        manifest = self.root / self.FILENAME
        if manifest.is_file():
            with manifest.open() as handle:
                data = json.load(handle)
            version = data.get("schema_version")
            if version not in (1, 2):
                raise ValueError("Unsupported FineLocNet Workbench settings version.")
            if version == 2:
                self.data_folder = self.root.parent
            for item in data["videos"]:
                item = dict(item)
                if version == 2:
                    name = item["path"]
                    if Path(name).name != name or "\\" in name or "/" in name:
                        raise ValueError(
                            "Saved input filenames must belong to the data folder."
                        )
                    item["path"] = str((self.data_folder / name).resolve())
                self.videos[item["path"]] = VideoSettings(**item)
            self.model_path = data.get("model_path")
            if self.model_path and data.get("model_path_relative"):
                model = (self.root / self.model_path).resolve()
                if not model.is_relative_to(self.root):
                    raise ValueError(
                        "Saved model location is outside the results folder."
                    )
                self.model_path = str(model)
            self.registration_options = data.get("registration_options", {})
            self.processing_options = data.get("processing_options", {})
            self.postprocessing_options = data.get("postprocessing_options", {})
        elif self.root.exists() and any(self.root.iterdir()):
            raise ValueError(
                "The results folder already contains files but has no valid workbench settings. "
                "Its contents were not overwritten."
            )

    @classmethod
    def from_data_folder(cls, directory):
        directory = Path(directory).expanduser().resolve()
        if directory.name in (cls.OUTPUT_DIRECTORY, cls.LEGACY_OUTPUT_DIRECTORY):
            directory = directory.parent
        if not directory.is_dir():
            raise ValueError(f"Data folder does not exist: {directory}")
        videos = sorted(
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in (".tif", ".tiff")
        )
        if not videos:
            raise ValueError(f"No TIFF videos found directly in {directory}.")
        project = cls(directory / cls.OUTPUT_DIRECTORY, data_folder=directory)
        present = {str(path.resolve()) for path in videos}
        project.videos = {
            key: settings for key, settings in project.videos.items() if key in present
        }
        for path in videos:
            project.add_video(path)
        project._import_legacy_results()
        project.save()
        return project

    def _import_legacy_results(self):
        legacy_root = self.data_folder / self.LEGACY_OUTPUT_DIRECTORY
        if not legacy_root.is_dir():
            return
        for key, settings in list(self.videos.items()):
            current = self.result(key)
            if current.root.exists() and any(current.root.iterdir()):
                continue
            stem = Path(key).stem
            role_pattern = re.compile(re.escape(stem) + r"__dna_ch([1-9]\d*)")
            candidates = []
            modality = detect_tiff_modality(key)
            sources = [
                source
                for source in sorted(legacy_root.iterdir())
                if source.is_dir()
                and (source / "meta.json").is_file()
                and role_pattern.fullmatch(source.name)
            ]
            fallback = legacy_root / stem
            if not sources and (fallback / "meta.json").is_file():
                sources = [fallback]
            for source in sources:
                role = role_pattern.fullmatch(source.name)
                try:
                    metadata = json.loads((source / "meta.json").read_text())
                except json.JSONDecodeError as error:
                    raise ValueError(f"{source}: invalid saved metadata.") from error
                if not isinstance(metadata, dict):
                    raise ValueError(f"{source}: saved metadata must be a JSON object.")
                if not metadata.get("rois") and not any(
                    (source / name).is_file()
                    for name in ("tracks.csv", "detections.csv", "raw_loc.csv")
                ):
                    continue
                saved_name = str(metadata.get("video", "")).replace("\\", "/")
                if saved_name.rsplit("/", 1)[-1] != Path(key).name:
                    raise ValueError(
                        f"{source}: saved video does not match {Path(key).name}."
                    )
                dna = metadata.get(
                    "dna_channel_index",
                    int(role.group(1)) - 1 if role else modality.dna_channel,
                )
                cell = metadata.get("cell_channel_index", modality.cell_channel)
                if type(dna) is not int or (cell is not None and type(cell) is not int):
                    raise ValueError(f"{source}: invalid saved channel roles.")
                if role and int(role.group(1)) - 1 != dna:
                    raise ValueError(
                        f"{source}: saved DNA channel disagrees with its result folder."
                    )
                if settings.roles_confirmed and (
                    dna != settings.dna_channel or cell != settings.cell_channel
                ):
                    continue
                pixel = metadata.get("pixel_size_nm")
                interval = metadata.get("frame_interval_s")
                if interval is None and "frame_interval_seconds" in metadata:
                    seconds = float(metadata["frame_interval_seconds"])
                    frames = float(metadata.get("frame_interval_frames", 1))
                    if not math.isfinite(frames) or frames <= 0:
                        raise ValueError(f"{source}: invalid saved frame interval.")
                    interval = seconds / frames
                calibrated = pixel is not None and interval is not None
                restored = VideoSettings(
                    path=key,
                    dna_channel=dna,
                    cell_channel=cell,
                    pixel_size_nm=float(pixel) if pixel is not None else None,
                    frame_interval_s=float(interval) if interval is not None else None,
                    roles_confirmed=calibrated,
                )
                if calibrated:
                    restored.validate()
                elif (source / "tracks.csv").is_file():
                    raise ValueError(
                        f"{source}: tracked results have no saved calibration."
                    )
                if "tiff_shape" in metadata and metadata["tiff_shape"] != list(
                    modality.shape
                ):
                    raise ValueError(
                        f"{source}: saved TIFF shape does not match the input."
                    )
                candidates.append((source, metadata, restored))
            if len(candidates) > 1:
                raise ValueError(
                    f"{Path(key).name}: multiple app_v2 channel results were found. "
                    "Automatic import requires an unambiguous result."
                )
            if not candidates:
                continue
            source, metadata, restored = candidates[0]
            destination = VideoResult(
                key,
                results_root=current.root.parent,
                dna_channel=restored.dna_channel,
                cell_channel=restored.cell_channel,
            )
            if destination.root.exists() and any(destination.root.iterdir()):
                continue
            destination.root.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(
                prefix=".legacy-import-", dir=destination.root.parent
            ) as temporary:
                staged = Path(temporary) / "result"
                staged.mkdir()
                for name in (
                    "raw_loc.csv",
                    "detections.csv",
                    "tracks.csv",
                    "relative_tracks.csv",
                    "cell_motion.csv",
                    "mip.npy",
                    "data_test/roi_index.json",
                ):
                    path = source / name
                    if path.is_file():
                        target = staged / name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(path, target)
                for name in ("msd", "relative_msd"):
                    for path in sorted((source / name).glob("*.csv")):
                        target = staged / name / path.name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(path, target)
                metadata = dict(
                    metadata,
                    video=key,
                    stem=stem,
                    legacy_import={
                        "format": "app_v2",
                        "source_directory": source.relative_to(
                            self.data_folder
                        ).as_posix(),
                    },
                )
                metadata["frame_interval_s"] = restored.frame_interval_s
                (staged / "meta.json").write_text(json.dumps(metadata, indent=2))
                if destination.root.exists():
                    destination.root.rmdir()
                staged.rename(destination.root)
            self.videos[key] = restored
            self.imported_videos.append(Path(key).name)
            self.save()

    def save(self):
        self.root.mkdir(parents=True, exist_ok=True)
        videos = [vars(settings).copy() for settings in self.videos.values()]
        if self.data_folder is not None:
            for item in videos:
                item["path"] = Path(item["path"]).name
        model_path = self.model_path
        model_relative = bool(model_path and Path(model_path).is_relative_to(self.root))
        if model_relative:
            model_path = Path(model_path).relative_to(self.root).as_posix()
        data = {
            "schema_version": 2 if self.data_folder is not None else 1,
            "videos": videos,
            "model_path": model_path,
            "model_path_relative": model_relative,
            "registration_options": self.registration_options,
            "processing_options": self.processing_options,
            "postprocessing_options": self.postprocessing_options,
        }
        temporary = self.root / (self.FILENAME + ".tmp")
        temporary.write_text(json.dumps(data, indent=2))
        temporary.replace(self.root / self.FILENAME)

    def add_video(self, path):
        path = Path(path).expanduser().resolve()
        if not path.is_file() or path.suffix.lower() not in (".tif", ".tiff"):
            raise ValueError(f"Input is not a TIFF file: {path}")
        if self.data_folder is not None and path.parent != self.data_folder:
            raise ValueError("Choose videos from the selected data folder.")
        if self.data_folder is not None and "\\" in path.name:
            raise ValueError("TIFF filenames cannot contain backslashes.")
        if self.data_folder is None and (
            self.root == path.parent or self.root.is_relative_to(path.parent)
        ):
            raise ValueError("Keep the project outside the raw TIFF directory.")
        key = str(path)
        if key not in self.videos:
            modality = detect_tiff_modality(path)
            self.videos[key] = VideoSettings(
                path=key,
                dna_channel=modality.dna_channel,
                cell_channel=modality.cell_channel,
                pixel_size_nm=(
                    modality.pixel_size_nm
                    if modality.pixel_size_nm is not None
                    else DEFAULT_PIXEL_SIZE_NM
                ),
                frame_interval_s=modality.frame_interval_s,
            )
        self.save()
        return self.videos[key]

    def result(self, path):
        key = str(Path(path).expanduser().resolve())
        settings = self.videos[key]
        identity = Path(key).name if self.data_folder is not None else key
        token = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:10]
        return VideoResult(
            settings.path,
            results_root=self.root / "results" / token,
            dna_channel=settings.dna_channel,
            cell_channel=settings.cell_channel,
        )
