"""Find the brain regions of one T1. Prints the time and memory it took."""

import argparse
import ctypes
import os
import resource
import struct
import sys
import time
from pathlib import Path

from seegfellow.synthseg import segment, usable_threads
from seegfellow.volume import load_volume, save_volume

RUSAGE_INFO_V4 = 4
RUSAGE_ID_BYTES = 16
LIFETIME_MAX_FOOTPRINT = 28  # place among the 8-byte fields after the id


def peak_memory_bytes() -> int:
    """The most memory this process has held; on a Mac, with what was compressed or swapped."""
    if sys.platform != "darwin":
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    buffer = ctypes.create_string_buffer(512)
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    libproc.proc_pid_rusage(os.getpid(), RUSAGE_INFO_V4, buffer)
    fields = struct.unpack_from(f"<{LIFETIME_MAX_FOOTPRINT + 1}Q", buffer, RUSAGE_ID_BYTES)
    return fields[LIFETIME_MAX_FOOTPRINT]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("t1", type=Path)
    parser.add_argument("out", type=Path, help="label volume to write, .nii.gz")
    parser.add_argument("--models", type=Path, default=Path("models/synthseg"))
    args = parser.parse_args()

    start = time.monotonic()
    save_volume(segment(load_volume(args.t1), args.models, usable_threads()), args.out)
    seconds = time.monotonic() - start
    print(f"segmentation written: {args.out}")
    print(f"seconds: {seconds:.0f}")
    print(f"peak memory GB: {peak_memory_bytes() / 1e9:.1f}")


if __name__ == "__main__":
    main()
