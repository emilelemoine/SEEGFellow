"""Write a small synthetic case for trying the app. It holds no patient data."""

import argparse
from pathlib import Path

from seegfellow.phantom import make_phantom_case


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="case folder to write, new or empty")
    folder = parser.parse_args().folder
    make_phantom_case(folder)
    print(f"demo case written: {folder}")


if __name__ == "__main__":
    main()
