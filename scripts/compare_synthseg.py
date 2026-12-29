"""Count the voxels where two label volumes on one grid differ. Exits 1 above 0.5 %."""

import argparse
import sys
from pathlib import Path

import numpy as np

from seegfellow.volume import load_volume

MAX_SHARE = 0.005


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ours", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()

    ours, reference = load_volume(args.ours), load_volume(args.reference)
    if ours.data.shape != reference.data.shape or not np.allclose(ours.affine, reference.affine):
        sys.exit("The two volumes are not on the same grid.")
    compared = np.count_nonzero((ours.data != 0) | (reference.data != 0))
    differ = np.count_nonzero(ours.data != reference.data)
    share = differ / max(compared, 1)
    print(f"voxels compared: {compared}")
    print(f"labels differ: {differ} ({100 * share:.3f} %)")
    sys.exit(int(share > MAX_SHARE))


if __name__ == "__main__":
    main()
