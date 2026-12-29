# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#     "numpy<2", "tensorflow==2.15.1", "tf2onnx==1.16.1", "surfa", "nibabel", "scipy",
# ]
# ///
"""Write what the engine needs from the SynthSeg files of a FreeSurfer installation.

The networks are built by FreeSurfer's own `mri_synthseg` program and saved as ONNX files.
The ends of the two that name labels are files of their own. They make an array for each label,
which is too much memory for a whole head at once. The blur that mri_synthseg adds after the
last one is left to the engine for the same reason.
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
SPLIT = {"unet2", "unet_parc"}  # their end is a file of its own
N_GROUPS = 5  # classes of the first two networks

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
        if name in SPLIT:
            network, head = split_before_labels(name, network)
            save(head, out / f"{name}_head.onnx")
        save(network, out / f"{name}.onnx")
    (out / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    (out / "NOTICE.txt").write_text(NOTICE, encoding="utf-8")
    return len(list(out.glob("*.onnx")))


def split_before_labels(name: str, network) -> tuple:
    """The network up to its last features, and from there to its posteriors."""
    from tensorflow import keras

    likelihood = network.get_layer(f"{name}_likelihood")
    features = keras.layers.Input([None, None, None, likelihood.input.shape[-1]])
    posteriors = network.get_layer(f"{name}_prediction")(likelihood(features))
    return keras.Model(network.inputs, likelihood.input), keras.Model(features, posteriors)


def save(network, file: Path) -> None:
    import tensorflow as tf
    import tf2onnx

    shape = [1, *network.inputs[0].shape[1:]]
    signature = [tf.TensorSpec(shape, tf.float32, name="input")]
    model, _ = tf2onnx.convert.from_keras(network, signature, opset=OPSET)
    use_less_memory(model.graph)
    file.write_bytes(model.SerializeToString())
    print(f"{file.name}: {shape[-1]} channels in, {network.outputs[0].shape[-1]} out")


def use_less_memory(graph) -> None:
    """Rewrite the two places where whole copies of the largest arrays are held side by side."""
    replace_upsampling(graph)
    split_convolutions_of_joined_arrays(graph)
    remove_unused(graph)


def replace_upsampling(graph) -> None:
    """Keras doubles each axis by a chain of copies; one Resize does the same."""
    from onnx import helper, numpy_helper

    chain = {"Reshape", "Tile", "Unsqueeze", "Transpose"}
    scales = numpy_helper.from_array(np.array([1, 1, 2, 2, 2], np.float32), "doubled")
    graph.initializer.append(scales)
    maker = {output: node for node in graph.node for output in node.output}
    for index, last in enumerate(list(graph.node)):
        before = maker.get(last.input[0]) if last.op_type == "Transpose" else None
        is_doubled = before is not None and before.op_type == "Reshape" and "_up_" in before.name
        if not is_doubled or not is_last(graph, index, chain):
            continue
        source = last.input[0]
        while maker[source].op_type in chain:
            source = maker[source].input[0]
        resize = helper.make_node(
            "Resize",
            [source, "", scales.name],
            [last.output[0]],
            mode="nearest",
            coordinate_transformation_mode="asymmetric",
            nearest_mode="floor",
        )
        graph.node[index].CopyFrom(resize)


def is_last(graph, index: int, chain: set[str]) -> bool:
    output = graph.node[index].output[0]
    return not any(output in node.input and node.op_type in chain for node in graph.node)


def split_convolutions_of_joined_arrays(graph) -> None:
    """conv(join(a, b)) is conv(a) + conv(b), each with its share of the weights."""
    from onnx import helper, numpy_helper

    maker = {output: node for node in graph.node for output in node.output}
    weights = {array.name: array for array in graph.initializer}
    nodes = []
    for node in graph.node:
        joined = maker.get(node.input[0]) if node.op_type == "Conv" else None
        if joined is None or joined.op_type != "Concat":
            nodes.append(node)
            continue
        kernel = numpy_helper.to_array(weights[node.input[1]])
        n_first = kernel.shape[1] - channels_of(graph, maker, weights, joined.input[1])
        attributes = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        parts = []
        for part, share in enumerate((kernel[:, :n_first], kernel[:, n_first:])):
            name = f"{node.input[1]}_{part}"
            graph.initializer.append(numpy_helper.from_array(share.copy(), name))
            bias = list(node.input[2:]) if part == 0 else []
            parts.append(f"{node.output[0]}_{part}")
            inputs = [joined.input[part], name, *bias]
            nodes.append(helper.make_node("Conv", inputs, [parts[-1]], **attributes))
        nodes.append(helper.make_node("Add", parts, [node.output[0]]))
    del graph.node[:]
    graph.node.extend(nodes)


def channels_of(graph, maker: dict, weights: dict, array: str) -> int:
    """How many channels an array has: as many as the convolution it comes from makes."""
    while maker[array].op_type != "Conv":
        array = maker[array].input[0]
    return weights[maker[array].input[1]].dims[0]


def remove_unused(graph) -> None:
    kept, wanted = [], {output.name for output in graph.output}
    for node in reversed(graph.node):
        if wanted.intersection(node.output):
            kept.append(node)
            wanted.update(node.input)
    initializers = [array for array in graph.initializer if array.name in wanted]
    del graph.node[:], graph.initializer[:]
    graph.node.extend(reversed(kept))
    graph.initializer.extend(initializers)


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
