"""TIFF modality detection and memory-efficient channel access."""

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import tifffile


_RED_CHANNEL_RE = re.compile(
    r"(red|cy3|cy5|texas|alexa\s*(?:5|6)|rfp|mcherry|far[-_ ]?red)",
    re.IGNORECASE,
)
_DNA_CHANNEL_RE = re.compile(
    r"(cfp|lac|dna|chromatin|histone|hoechst|dapi)",
    re.IGNORECASE,
)


def preview_channel_limits(stack):
    frame_step = max(1, stack.shape[0] // 20)
    spatial_step = max(1, min(stack.shape[-2:]) // 400)
    sample = np.asarray(
        stack[::frame_step, ::spatial_step, ::spatial_step], dtype=np.float32
    )
    lower = float(np.percentile(sample, 1))
    upper = float(np.percentile(sample, 99.9))
    return lower, upper if upper > lower else lower + 1.0


def normalize_preview_channel(frame, limits):
    lower, upper = limits
    return np.clip(
        (np.asarray(frame, dtype=np.float32) - lower) / (upper - lower), 0.0, 1.0
    )


@dataclass(frozen=True)
class TiffModality:
    mode: str
    axes: str
    shape: Tuple[int, ...]
    channel_names: Tuple[str, ...]
    channel_wavelengths_nm: Tuple[Optional[float], ...]
    dna_channel: int
    cell_channel: Optional[int]
    pixel_size_nm: Optional[float]
    frame_interval_s: Optional[float]

    @property
    def is_dual_channel(self) -> bool:
        return self.has_cell_reference and len(self.channel_names) > 1

    @property
    def has_cell_reference(self) -> bool:
        return self.cell_channel is not None

    @property
    def dna_channel_name(self) -> str:
        return self.channel_names[self.dna_channel]

    @property
    def cell_channel_name(self) -> Optional[str]:
        if self.cell_channel is None:
            return None
        return self.channel_names[self.cell_channel]

    def summary(self) -> str:
        if self.has_cell_reference and not self.is_dual_channel:
            return "Single-channel GPP TIFF: shared image reference with tracked DNA masked"
        if not self.is_dual_channel:
            return "Single-channel GPP TIFF"
        return (
            "Dual-channel cell/DNA TIFF: {0} -> DNA inference; {1} -> cell registration"
        ).format(self.dna_channel_name, self.cell_channel_name)


def _metadata_values(info: str, label: str):
    pattern = re.compile(
        r"^{0}\s*#(\d+)\s*=\s*(.*?)\s*$".format(re.escape(label)),
        re.MULTILINE,
    )
    return {int(index) - 1: value for index, value in pattern.findall(info)}


def _metadata_float(info: str, label: str) -> Optional[float]:
    match = re.search(
        r"^{0}\s*=\s*([-+0-9.eE]+)".format(re.escape(label)),
        info,
        re.MULTILINE,
    )
    return float(match.group(1)) if match else None


def _quantity(value, unit, scales, label):
    normalized = str(unit).strip().lower().replace("\u00b5", "u").replace("\u03bc", "u")
    if normalized not in scales:
        raise ValueError(f"Unsupported {label} unit in TIFF metadata: {unit}")
    return float(value) * scales[normalized]


@lru_cache(maxsize=128)
def _detect_cached(path: str, mtime_ns: int) -> TiffModality:
    del mtime_ns
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        axes = str(series.axes)
        if axes in ("QYX", "IYX"):
            axes = "TYX"
        shape = tuple(int(value) for value in series.shape)
        if "X" not in axes or "Y" not in axes:
            raise ValueError(f"TIFF must contain X/Y axes; found {axes}.")
        for axis, size in zip(axes, shape):
            if axis not in "TCYX" and size != 1:
                raise ValueError(
                    f"Unsupported non-singleton TIFF axis {axis} in {axes}."
                )
        imagej = tif.imagej_metadata or {}
        info = str(imagej.get("Info", ""))
        ome_root = None
        if tif.ome_metadata:
            try:
                ome_root = ET.fromstring(tif.ome_metadata)
            except ET.ParseError as error:
                raise ValueError(f"Cannot parse OME metadata in {path}.") from error

        if "C" in axes:
            n_channels = int(shape[axes.index("C")])
        else:
            n_channels = 1

        names_by_index = _metadata_values(info, "Channel name")
        wavelength_values = _metadata_values(info, "Channel Wavelength Value")
        ome_channels = []
        if ome_root is not None:
            ome_channels = [
                element
                for element in ome_root.iter()
                if element.tag.rsplit("}", 1)[-1] == "Channel"
            ]
            for index, channel in enumerate(ome_channels[:n_channels]):
                if channel.get("Name"):
                    names_by_index.setdefault(index, channel.get("Name"))
                wavelength = channel.get("EmissionWavelength") or channel.get(
                    "ExcitationWavelength"
                )
                if wavelength:
                    wavelength_values.setdefault(index, wavelength)
        names = tuple(
            names_by_index.get(index, "channel {0}".format(index + 1))
            for index in range(n_channels)
        )
        wavelengths = tuple(
            float(wavelength_values[index]) if index in wavelength_values else None
            for index in range(n_channels)
        )

        if n_channels == 1:
            dna_channel = 0
            cell_channel = None
            mode = "single_channel"
        elif n_channels == 2:
            dna_name_matches = [
                index
                for index, name in enumerate(names)
                if _DNA_CHANNEL_RE.search(name)
            ]
            red_name_matches = [
                index
                for index, name in enumerate(names)
                if _RED_CHANNEL_RE.search(name)
            ]
            known_wavelengths = [
                (value, index)
                for index, value in enumerate(wavelengths)
                if value is not None
            ]
            if len(dna_name_matches) == 1:
                dna_channel = dna_name_matches[0]
            elif len(red_name_matches) == 1:
                dna_channel = red_name_matches[0]
            elif known_wavelengths:
                dna_channel = max(known_wavelengths)[1]
            else:
                # ImageJ normally stores channels in acquisition order. For an
                # unlabeled two-channel file, the red detector is conventionally
                # the second channel.
                dna_channel = 1
            cell_channel = 1 - dna_channel
            mode = "dual_channel_cell_dna"
        else:
            raise ValueError(
                "Unsupported TIFF modality: expected one or two channels, "
                "found {0} in axes {1} with shape {2}".format(n_channels, axes, shape)
            )

        pixel_size_um = _metadata_float(info, "Physical pixel size")
        if pixel_size_um is None:
            calibration = re.search(
                r"^Calibration\s*=\s*\(\s*([-+0-9.eE]+)",
                info,
                re.MULTILINE,
            )
            pixel_size_um = float(calibration.group(1)) if calibration else None
        if pixel_size_um is None and ome_root is not None:
            pixels = next(
                (
                    element
                    for element in ome_root.iter()
                    if element.tag.rsplit("}", 1)[-1] == "Pixels"
                ),
                None,
            )
            if pixels is not None and pixels.get("PhysicalSizeX"):
                pixel_size_nm = _quantity(
                    pixels.get("PhysicalSizeX"),
                    pixels.get("PhysicalSizeXUnit", "um"),
                    {"nm": 1.0, "um": 1000.0, "mm": 1000000.0, "m": 1e9},
                    "pixel size",
                )
                pixel_size_um = pixel_size_nm / 1000.0
        pixel_size_nm = pixel_size_um * 1000.0 if pixel_size_um is not None else None

        frame_interval_s = imagej.get("finterval")
        if frame_interval_s is not None:
            frame_interval_s = float(frame_interval_s)
        elif ome_root is not None:
            pixels = next(
                (
                    element
                    for element in ome_root.iter()
                    if element.tag.rsplit("}", 1)[-1] == "Pixels"
                ),
                None,
            )
            if pixels is not None and pixels.get("TimeIncrement"):
                frame_interval_s = _quantity(
                    pixels.get("TimeIncrement"),
                    pixels.get("TimeIncrementUnit", "s"),
                    {
                        "s": 1.0,
                        "ms": 0.001,
                        "us": 1e-6,
                        "ns": 1e-9,
                        "min": 60.0,
                        "h": 3600.0,
                    },
                    "frame interval",
                )

    return TiffModality(
        mode=mode,
        axes=axes,
        shape=shape,
        channel_names=names,
        channel_wavelengths_nm=wavelengths,
        dna_channel=dna_channel,
        cell_channel=cell_channel,
        pixel_size_nm=pixel_size_nm,
        frame_interval_s=frame_interval_s,
    )


def detect_tiff_modality(path) -> TiffModality:
    path = Path(path)
    return _detect_cached(str(path.resolve()), path.stat().st_mtime_ns)


def _open_array(path):
    try:
        return tifffile.memmap(str(path), mode="r")
    except ValueError:
        return tifffile.imread(str(path))


def read_channel_stack(path, channel_index: int) -> np.ndarray:
    """Return one TIFF channel as a ``(time, y, x)`` array."""
    return read_channel_stacks(path, (channel_index,))[0]


def read_channel_stacks(path, channel_indices) -> tuple[np.ndarray, ...]:
    """Read requested channels with a single TIFF mapping or decode."""
    modality = detect_tiff_modality(path)
    array = _open_array(path)
    channels = {
        index: _channel_view(array, modality, index) for index in set(channel_indices)
    }
    return tuple(channels[index] for index in channel_indices)


def _channel_view(array, modality, channel_index):
    axes = list(modality.axes)

    if "C" in axes:
        channel_axis = axes.index("C")
        selection = [slice(None)] * array.ndim
        selection[channel_axis] = int(channel_index)
        array = array[tuple(selection)]
        axes.pop(channel_axis)
    elif channel_index != 0:
        raise IndexError("Single-channel TIFF only has channel index 0")

    for axis_index in range(len(axes) - 1, -1, -1):
        if axes[axis_index] in ("T", "Y", "X"):
            continue
        if array.shape[axis_index] != 1:
            raise ValueError(
                "Unsupported non-singleton TIFF axis {0} in {1}".format(
                    axes[axis_index], modality.axes
                )
            )
        array = np.take(array, 0, axis=axis_index)
        axes.pop(axis_index)

    if "T" not in axes:
        array = np.expand_dims(array, axis=0)
        axes.insert(0, "T")
    if set(axes) != {"T", "Y", "X"}:
        raise ValueError(
            "TIFF must resolve to T/Y/X axes; found {0}".format("".join(axes))
        )
    order = [axes.index(axis) for axis in ("T", "Y", "X")]
    return np.transpose(array, order)


def read_dna_stack(path) -> np.ndarray:
    modality = detect_tiff_modality(path)
    return read_channel_stack(path, modality.dna_channel)


def read_cell_stack(path) -> np.ndarray:
    modality = detect_tiff_modality(path)
    if modality.cell_channel is None:
        raise ValueError("Relative cell-motion analysis requires a dual-channel TIFF")
    return read_channel_stack(path, modality.cell_channel)
