"""Compare a fresh run with the reviewed electrodes of each case in a folder. Prints counts only."""

import argparse
from pathlib import Path

from seegfellow.case import CASE_FILE
from seegfellow.compare import case_line, compare_case, total_line


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="folder whose sub-folders are cases")
    folder = parser.parse_args().folder

    comparisons = []
    for case_file in sorted(folder.glob(f"[!.]*/{CASE_FILE}")):
        comparisons.append(compare_case(case_file.parent))
        print(case_line(len(comparisons), comparisons[-1]), flush=True)
    print(total_line(comparisons))


if __name__ == "__main__":
    main()
