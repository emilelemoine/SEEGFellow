"""Brain regions of a T1, as `mri_synthseg --parc --robust --cpu` gives them.

The pre- and post-processing are ported from SynthSeg (https://github.com/BBillot/SynthSeg,
Apache License 2.0); see THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy import ndimage

from seegfellow.volume import Volume

NETWORK_FILES = (
    "unet.onnx",
    "l2l.onnx",
    "unet2.onnx",
    "unet2_head.onnx",
    "unet_parc.onnx",
    "unet_parc_head.onnx",
)
TABLES_FILE = "labels.json"
MODELS_FOLDER = "synthseg"  # in the folder that holds all models

VOXEL_RANGE_MM = (0.95, 1.05)  # a scan outside it is resampled to 1 mm
RESAMPLING_BLUR = 0.25
GREY_PERCENTILES = (0.5, 99.5)
SIZE_STEP = 32  # the networks halve each axis this far
MIN_SIZE = 128

CORTEX_LABELS = (3, 42)
MIN_BRAIN_POSTERIOR = 0.25
MIN_LABEL_POSTERIOR = 0.2
SLAB_VOXELS = 16
MAX_THREADS = 8
PARCEL_BLUR_VOXELS = 0.5
PARCEL_BLUR_REACH = 1  # voxels


@dataclass(frozen=True)
class Prepared:
    """A T1 as the networks take it, and the way back to its own grid."""

    image: np.ndarray  # float32 (1, D, H, W, 1), values 0..1
    grid_affine: np.ndarray  # of the grid the result is returned on
    grid_shape: tuple[int, int, int]

    def to_network(self, array: np.ndarray) -> np.ndarray:
        """From the grid to the networks' space; further axes are kept."""
        return _pad(_to_ras(array, self.grid_affine), self.image.shape[1:4])

    def from_network(self, array: np.ndarray) -> np.ndarray:
        """Back from the networks' space to the grid."""
        return self.from_ras(self.unpad(array))

    def unpad(self, array: np.ndarray) -> np.ndarray:
        inner = np.array(self.grid_shape)[_ras_axes(self.grid_affine)]
        starts = (np.array(array.shape[:3]) - inner) // 2
        return array[tuple(slice(a, a + n) for a, n in zip(starts, inner, strict=True))]

    def from_ras(self, array: np.ndarray) -> np.ndarray:
        axes = _ras_axes(self.grid_affine)
        flipped = np.flip(array, _reversed_ras_axes(self.grid_affine))
        return np.moveaxis(flipped, range(3), axes)


def prepare(t1: Volume) -> Prepared:
    """Resample to 1 mm if need be, turn to right-anterior-superior, scale and pad."""
    low, high = VOXEL_RANGE_MM
    sizes = t1.voxel_size()
    volume = _at_one_mm(t1) if np.any((sizes < low) | (sizes > high)) else t1
    grey = np.asarray(volume.data, dtype=np.float64)
    darkest, brightest = np.percentile(grey, GREY_PERCENTILES)
    scaled = (np.clip(grey, darkest, brightest) - darkest) / max(brightest - darkest, 1e-12)
    ras = _to_ras(scaled.astype(np.float32), volume.affine)
    shape = tuple(max(MIN_SIZE, SIZE_STEP * -(-n // SIZE_STEP)) for n in ras.shape)
    i, j, k = grey.shape
    return Prepared(_pad(ras, shape)[None, ..., None], volume.affine, (i, j, k))


def labels_from_posteriors(
    seg_post: np.ndarray, parc_post: np.ndarray, prepared: Prepared, tables: dict
) -> np.ndarray:
    """Label numbers on the grid, int32, from posteriors (D, H, W, labels) of the networks."""
    posteriors = prepared.unpad(seg_post).copy()
    regions = posteriors[..., 1:]  # a view; the first channel is the background
    is_brain = _largest_component(regions.sum(axis=-1) > MIN_BRAIN_POSTERIOR)
    regions[~is_brain] = 0.0
    regions[regions <= MIN_LABEL_POSTERIOR] = 0.0
    labels = np.array(tables["segmentation"], dtype=np.int32)[posteriors.argmax(axis=-1)]

    is_cortex = np.isin(labels, CORTEX_LABELS)
    parcels = prepared.unpad(parc_post)[is_cortex]
    parcels[:, 0] = 0.0  # what is cortex is some parcel of it
    labels[is_cortex] = np.array(tables["parcellation"], dtype=np.int32)[parcels.argmax(axis=-1)]
    return prepared.from_ras(labels)


def usable_threads() -> int:
    """All but one of the processor's cores, up to 8."""
    return max(1, min(MAX_THREADS, (os.cpu_count() or 1) - 1))


def find_models(folder: Path) -> Path | None:
    """Where in `folder` the files that `segment` reads are: in `synthseg/`, or right there."""
    return next((place for place in (folder / MODELS_FOLDER, folder) if _has_models(place)), None)


def _has_models(folder: Path) -> bool:
    # Unlike Path.is_file, isfile raises nothing when a network drive is away.
    return all(os.path.isfile(folder / name) for name in (*NETWORK_FILES, TABLES_FILE))


def segment(
    t1: Volume,
    models_dir: Path,
    threads: int,
    progress: Callable[[float, str], None] | None = None,
) -> Volume:
    """The brain regions of a T1, on its own grid or on a 1 mm one."""
    if not _has_models(models_dir):
        raise FileNotFoundError(f"The SynthSeg models are not in {models_dir}.")
    report = progress or (lambda fraction, message: None)
    message = "Finding brain regions"
    tables = json.loads((models_dir / TABLES_FILE).read_text(encoding="utf-8"))
    labels = np.array(tables["segmentation"])
    unet, l2l, unet2, unet2_head, unet_parc, parc_head = (
        models_dir / name for name in NETWORK_FILES
    )

    prepared = prepare(t1)
    image = prepared.image
    report(0.05, message)
    groups = _run(unet, image, threads)
    report(0.3, message)
    groups = _run(l2l, _one_hot(groups.argmax(axis=-1), groups.shape[-1]), threads)
    report(0.5, message)
    classes = _one_hot(groups.argmax(axis=-1), groups.shape[-1])
    seg_post = _run_by_slab(
        unet2_head,
        _run(unet2, np.concatenate([image, classes], axis=-1), threads),
        len(labels),
        threads,
    )
    report(0.75, message)
    is_cortex = np.isin(labels[seg_post.argmax(axis=-1)], CORTEX_LABELS)
    classes = _one_hot(is_cortex.astype(int), 2)
    features = _run(unet_parc, np.concatenate([image, classes], axis=-1), threads)
    n_parcels = len(tables["parcellation"])
    parc_post = np.zeros((*is_cortex.shape, n_parcels), np.float32)
    if (near := _box_around(is_cortex, PARCEL_BLUR_REACH)) is not None:
        parc_post[near] = _run_by_slab(parc_head, features[near], n_parcels, threads)
        _blur_channels(parc_post[near][0])
    report(0.95, message)
    result = labels_from_posteriors(seg_post[0], parc_post[0], prepared, tables)
    report(1.0, message)
    return Volume(result, prepared.grid_affine)


def _run(network: Path, values: np.ndarray, threads: int) -> np.ndarray:
    """One network's output. It is loaded for this and let go, so that only one is in memory."""
    return _output(_load(network, threads), values)


def _run_by_slab(network: Path, values: np.ndarray, n_out: int, threads: int) -> np.ndarray:
    """The same, for a network that looks at each voxel alone."""
    session = _load(network, threads)
    result = np.empty((*values.shape[:-1], n_out), np.float32)
    for start in range(0, values.shape[1], SLAB_VOXELS):
        slab = np.s_[:, start : start + SLAB_VOXELS]
        result[slab] = _output(session, values[slab])
    return result


def _load(network: Path, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.enable_cpu_mem_arena = False  # it keeps more memory than the network needs
    return ort.InferenceSession(str(network), options, providers=["CPUExecutionProvider"])


def _output(session: ort.InferenceSession, values: np.ndarray) -> np.ndarray:
    result = session.run(None, {session.get_inputs()[0].name: values})[0]
    return np.array(result)  # a copy: the original keeps all the session's memory


def _blur_channels(posteriors: np.ndarray) -> None:
    for channel in np.moveaxis(posteriors, -1, 0):
        channel[...] = ndimage.gaussian_filter(
            channel, PARCEL_BLUR_VOXELS, mode="constant", radius=PARCEL_BLUR_REACH
        )


def _box_around(mask: np.ndarray, margin: int) -> tuple[slice, ...] | None:
    """Slices that hold everything in the mask; None when it is empty."""
    found = ndimage.find_objects(mask.astype(np.int8))
    if not found:
        return None
    return tuple(slice(max(0, s.start - margin), s.stop + margin) for s in found[0])


def _one_hot(classes: np.ndarray, n_classes: int) -> np.ndarray:
    return (classes[..., None] == np.arange(n_classes)).astype(np.float32)


def _at_one_mm(volume: Volume) -> Volume:
    factor = volume.voxel_size()  # new voxels per old one
    sigmas = np.where(factor > 1, 0.0, RESAMPLING_BLUR / factor)
    smooth = ndimage.gaussian_filter(np.asarray(volume.data, dtype=np.float64), sigmas)
    first = (1 / factor - 1) / 2  # in old voxels, the centre of the first new one
    shape = tuple(int(n) for n in np.ceil(np.array(smooth.shape) * factor))
    step = np.diag([*(1 / factor), 1.0])
    step[:3, 3] = first
    data = ndimage.affine_transform(smooth, step, output_shape=shape, order=1, mode="nearest")
    return Volume(np.asarray(data), volume.affine @ step)


def _ras_axes(affine: np.ndarray) -> np.ndarray:
    """The array axis that runs most nearly along each of right, anterior and superior."""
    axes = np.argmax(np.abs(np.linalg.inv(affine)[:3, :3]), axis=0)
    for axis in range(3):
        if axis not in axes:
            values, counts = np.unique(axes, return_counts=True)
            axes[np.flatnonzero(axes == values[np.argmax(counts)])[-1]] = axis
    return axes


def _reversed_ras_axes(affine: np.ndarray) -> tuple[int, ...]:
    axes = _ras_axes(affine)
    return tuple(world for world in range(3) if affine[world, axes[world]] < 0)


def _to_ras(array: np.ndarray, affine: np.ndarray) -> np.ndarray:
    turned = np.moveaxis(array, _ras_axes(affine), range(3))
    return np.flip(turned, _reversed_ras_axes(affine))


def _pad(array: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    margins = [
        ((n - m) // 2, n - m - (n - m) // 2) for n, m in zip(shape, array.shape[:3], strict=True)
    ]
    return np.pad(array, margins + [(0, 0)] * (array.ndim - 3))


def _largest_component(mask: np.ndarray) -> np.ndarray:
    labels = np.zeros(mask.shape, dtype=np.int32)
    ndimage.label(mask, output=labels)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0  # what is outside the mask
    return (labels == sizes.argmax()) & mask
