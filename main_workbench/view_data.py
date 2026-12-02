"""Read-only video payloads and a bounded cache for background preview loading."""

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import pipeline
from .modality import TiffModality, preview_channel_limits, read_channel_stacks
from .roi import Roi
from .storage import VideoResult


class VideoLoadCancelled(RuntimeError):
    pass


@dataclass
class VideoView:
    metadata: dict
    modality: TiffModality
    stack: np.ndarray
    cell_stack: np.ndarray | None
    limits: dict[str, tuple[float, float]]
    tracks: pd.DataFrame
    detections: pd.DataFrame | None
    rois: list[Roi]
    included: set[int]
    relative: pd.DataFrame | None
    cell_motion: pd.DataFrame | None
    msd: tuple[dict[int, pd.DataFrame], pd.DataFrame]
    relative_msd: tuple[dict[int, pd.DataFrame], pd.DataFrame]


def _allocated_bytes(stacks):
    owners = {}
    for array in stacks:
        while isinstance(array.base, np.ndarray):
            array = array.base
        if not isinstance(array, np.memmap):
            owners[id(array)] = array.nbytes
    return sum(owners.values())


class VideoReader:
    def __init__(self, *, max_cache_bytes: int = 512 * 1024**2):
        self._max_cache_bytes = max_cache_bytes
        self._cache = OrderedDict()
        self._cache_bytes = 0

    def read(
        self,
        result: VideoResult,
        progress: Callable[[str], None],
        cancelled: Callable[[], bool],
    ) -> VideoView:
        def checkpoint():
            if cancelled():
                raise VideoLoadCancelled("Video selection changed.")

        checkpoint()
        modality = result.modality
        channels = (modality.dna_channel,)
        if modality.cell_channel is not None:
            channels += (modality.cell_channel,)
        stat = result.video_path.stat()
        key = (str(result.video_path.resolve()), stat.st_mtime_ns, stat.st_size, channels)
        cached = self._cache.get(key)
        if cached is None:
            progress(f"Reading {result.video_path.name}...")
            stacks = read_channel_stacks(result.video_path, channels)
            checkpoint()
            progress(f"Preparing preview for {result.video_path.name}...")
            limits_by_channel = {
                channel: preview_channel_limits(stack)
                for channel, stack in dict(zip(channels, stacks)).items()
            }
            checkpoint()
            allocated = _allocated_bytes(stacks)
            cached = (stacks, limits_by_channel, allocated)
            if allocated <= self._max_cache_bytes:
                self._cache[key] = cached
                self._cache_bytes += allocated
                while len(self._cache) > 2 or self._cache_bytes > self._max_cache_bytes:
                    _, (_, _, removed_bytes) = self._cache.popitem(last=False)
                    self._cache_bytes -= removed_bytes
        else:
            self._cache.move_to_end(key)
        stacks, limits_by_channel, _ = cached
        limits = {"dna": limits_by_channel[modality.dna_channel]}
        cell_stack = None
        if modality.cell_channel is not None:
            cell_stack = stacks[1]
            limits["cell"] = limits_by_channel[modality.cell_channel]
        progress(f"Reading saved results for {result.video_path.name}...")
        metadata = result.load_meta()
        tracks = result.load_tracks()
        if tracks is None:
            tracks = pd.DataFrame(columns=["frame", "id", "x", "y", "z"])
        checkpoint()
        msd = pipeline.load_msd(result, tracks)
        checkpoint()
        relative = pipeline.relative_tracks_for_msd(result, tracks)
        relative_msd = pipeline.load_relative_msd(result, relative)
        checkpoint()
        return VideoView(
            metadata=metadata,
            modality=modality,
            stack=stacks[0],
            cell_stack=cell_stack,
            limits=limits,
            tracks=tracks,
            detections=result.load_detections(),
            rois=[Roi.from_dict(roi) for roi in metadata.get("rois", [])],
            included=result.load_ensemble_bead_ids(tracks["id"]),
            relative=relative,
            cell_motion=result.load_cell_motion(),
            msd=msd,
            relative_msd=relative_msd,
        )
