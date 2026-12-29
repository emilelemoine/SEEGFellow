"""Starts the engine: `python -m seegfellow`, and the frozen program."""

import multiprocessing
import sys

from seegfellow.server import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
