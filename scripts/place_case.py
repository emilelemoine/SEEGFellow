"""Find the electrodes of one case and write its review images. Prints counts only."""

import argparse
import json
from pathlib import Path

from seegfellow.review_sheet import run_case


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_dir", type=Path, help="folder that holds ct.nii.gz")
    run = run_case(parser.parse_args().case_dir)

    record = json.loads((run / "run.json").read_text(encoding="utf-8"))
    electrodes = record["electrodes"].values()
    sources = [contact["source"] for e in electrodes for contact in e["contacts"]]
    measured, estimated = sources.count("measured"), sources.count("estimated")
    print(f"electrodes: {len(electrodes)}")
    print(f"contacts: {len(sources)} (measured {measured}, estimated {estimated})")
    print(f"electrodes with a warning: {sum(bool(e['flags']) for e in electrodes)}")
    print(f"metal spots in no electrode: {record['unowned_spots']}")
    print(f"seconds: {record['seconds']}")
    print(f"review images: {run}")


if __name__ == "__main__":
    main()
