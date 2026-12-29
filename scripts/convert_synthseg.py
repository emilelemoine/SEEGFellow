# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = ["numpy<2"]
# ///
"""Write what the engine needs from the SynthSeg files of a FreeSurfer installation."""

import argparse
import json
from pathlib import Path

import numpy as np


def region_names(models: Path) -> dict[int, str]:
    """Label number to name, as in FreeSurfer's own files."""
    pairs = {}
    for labels, names in (
        ("synthseg_segmentation_labels_2.0.npy", "synthseg_segmentation_names_2.0.npy"),
        ("synthseg_parcellation_labels.npy", "synthseg_parcellation_names.npy"),
    ):
        numbers = np.load(models / labels).tolist()
        pairs.update(zip(numbers, np.load(models / names).tolist(), strict=True))
    return dict(sorted({**pairs, 0: "background"}.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freesurfer", type=Path, required=True, help="FREESURFER_HOME")
    parser.add_argument("--names", type=Path, help="JSON file to write the region names to")
    args = parser.parse_args()
    if args.names:
        names = region_names(args.freesurfer / "models")
        args.names.write_text(json.dumps(names, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {len(names)} region names to {args.names}")


if __name__ == "__main__":
    main()
