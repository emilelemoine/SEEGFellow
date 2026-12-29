# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#     "numpy<2", "tensorflow==2.15.1", "tf2onnx==1.16.1", "surfa", "nibabel", "scipy",
# ]
# ///
"""Write what the engine needs from the SynthSeg files of a FreeSurfer installation.

The networks are built by FreeSurfer's own `mri_synthseg` program and saved as ONNX files.
"""

import argparse
import json
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path
from types import ModuleType

import numpy as np

OPSET = 17
SEGMENTATION_WEIGHTS = "synthseg_robust_2.0.h5"
PARCELLATION_WEIGHTS = "synthseg_parc_2.0.h5"
SEGMENTATION_LABELS = "synthseg_segmentation_labels_2.0.npy"
PARCELLATION_LABELS = "synthseg_parcellation_labels.npy"
N_GROUPS = 5  # classes of the first two networks
PARCELLATION_BLUR = 0.5  # voxels, as in mri_synthseg

# What `build_model` in mri_synthseg passes to `unet` with --robust and --parc.
COMMON = {
    "nb_levels": 5,
    "feat_mult": 2,
    "activation": "elu",
    "nb_conv_per_level": 2,
    "batch_norm": -1,
}

NOTICE = """\
The .onnx files in this folder hold the weights of SynthSeg as distributed with FreeSurfer,
converted to another file format. FreeSurfer is distributed under the FreeSurfer Software
License: https://surfer.nmr.mgh.harvard.edu/fswiki/FreeSurferSoftwareLicense
They are for research use. Do not pass them on without checking that license.

Billot B, Greve DN, Puonti O, Thielscher A, Van Leemput K, Fischl B, Dalca AV, Iglesias JE.
SynthSeg: Segmentation of brain MRI scans of any contrast and resolution without retraining.
Medical Image Analysis 86 (2023) 102789.

Billot B, Magdamo C, Cheng Y, Arnold SE, Das S, Iglesias JE. Robust machine learning
segmentation for large-scale analysis of heterogeneous clinical brain MRI datasets.
PNAS 120 (2023) e2216399120.
"""


def region_names(models: Path) -> dict[int, str]:
    """Label number to name, as in FreeSurfer's own files."""
    pairs = {}
    for labels, names in (
        (SEGMENTATION_LABELS, "synthseg_segmentation_names_2.0.npy"),
        (PARCELLATION_LABELS, "synthseg_parcellation_names.npy"),
    ):
        numbers = np.load(models / labels).tolist()
        pairs.update(zip(numbers, np.load(models / names).tolist(), strict=True))
    return dict(sorted({**pairs, 0: "background"}.items()))


def load_mri_synthseg(freesurfer: Path) -> ModuleType:
    """FreeSurfer's program as a module; it has no .py ending."""
    program = freesurfer / "python/scripts/mri_synthseg"
    loader = SourceFileLoader("mri_synthseg", str(program))
    spec = spec_from_loader("mri_synthseg", loader)
    module = module_from_spec(spec)
    loader.exec_module(module)
    return module


def convert(freesurfer: Path, out: Path) -> int:
    """Write the networks and `labels.json`, and return the number of networks."""
    import tensorflow as tf
    import tf2onnx

    synthseg = load_mri_synthseg(freesurfer)
    models = freesurfer / "models"
    labels = {
        "segmentation": np.unique(np.load(models / SEGMENTATION_LABELS)).tolist(),
        "parcellation": np.unique(np.load(models / PARCELLATION_LABELS)).tolist(),
    }
    n_labels, n_parcels = len(labels["segmentation"]), len(labels["parcellation"])
    small = {"nb_features": 24, "conv_size": 3}
    networks = {
        "unet": (1, SEGMENTATION_WEIGHTS, {**small, "nb_labels": N_GROUPS}),
        "l2l": (
            N_GROUPS,
            SEGMENTATION_WEIGHTS,
            {"nb_features": 16, "conv_size": 5, "nb_labels": N_GROUPS, "skip_n_concatenations": 2},
        ),
        "unet2": (1 + N_GROUPS, SEGMENTATION_WEIGHTS, {**small, "nb_labels": n_labels}),
        "unet_parc": (3, PARCELLATION_WEIGHTS, {**small, "nb_labels": n_parcels}),
    }

    out.mkdir(parents=True, exist_ok=True)
    for name, (channels, weights, arguments) in networks.items():
        shape = [None, None, None, channels]
        network = synthseg.unet(input_shape=shape, name=name, **COMMON, **arguments)
        before = [layer.get_weights() for layer in network.layers if layer.weights]
        network.load_weights(str(models / weights), by_name=True)
        after = [layer.get_weights() for layer in network.layers if layer.weights]
        check_all_loaded(name, before, after)
        if name == "unet_parc":
            blurred = synthseg.GaussianBlur(sigma=PARCELLATION_BLUR)(network.output)
            network = tf.keras.Model(inputs=network.inputs, outputs=blurred)
        signature = [tf.TensorSpec([1, *shape], tf.float32, name="input")]
        file = str(out / f"{name}.onnx")
        tf2onnx.convert.from_keras(network, signature, opset=OPSET, output_path=file)
        print(f"{name}: {channels} channels in, {arguments['nb_labels']} out")
    (out / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    (out / "NOTICE.txt").write_text(NOTICE, encoding="utf-8")
    return len(networks)


def check_all_loaded(name: str, before: list, after: list) -> None:
    """Loading by name skips a layer it does not find, without a word."""
    kept = [
        old[0].shape
        for old, new in zip(before, after, strict=True)
        if np.array_equal(old[0], new[0])
    ]
    if kept:
        raise SystemExit(f"{name}: {len(kept)} layers got no weights from the file")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freesurfer", type=Path, required=True, help="FREESURFER_HOME")
    parser.add_argument("--names", type=Path, help="JSON file to write the region names to")
    parser.add_argument("--out", type=Path, help="folder to write the ONNX networks to")
    args = parser.parse_args()
    if args.names:
        names = region_names(args.freesurfer / "models")
        args.names.write_text(json.dumps(names, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {len(names)} region names to {args.names}")
    if args.out:
        print(f"wrote {convert(args.freesurfer, args.out)} models to {args.out}")


if __name__ == "__main__":
    main()
