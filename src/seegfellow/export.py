"""One HTML file that shows a case in a browser, to look at and not to change."""

from __future__ import annotations

import base64
import gzip
import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from nibabel.nifti1 import Nifti1Image

from seegfellow.volume import load_volume

DATA_MARK = "<!-- case data -->"  # in the page that the app's build makes
SCAN_ENDING = ".nii.gz"
BRIGHTEST = 4095  # more greys than a screen shows, and few enough to compress well


def write_viewer(
    template: Path,
    out: Path,
    folder: Path,
    case: dict,
    files: Sequence[str],
    progress: Callable[[float, str], None],
) -> None:
    """Write the viewer page to `out`, with `case` and the `files` of the case folder in it."""
    before, after = template.read_text(encoding="utf-8").split(DATA_MARK)
    with out.open("w", encoding="utf-8", newline="\n") as page:
        page.write(before)
        page.write(_script(_as_script_text(case), 'type="application/json" id="case"'))
        for i, file in enumerate(files):
            progress(i / len(files), "Exporting the viewer")
            is_scan = file.endswith(SCAN_ENDING)
            data = _packed_scan(folder / file) if is_scan else (folder / file).read_bytes()
            content = base64.b64encode(data).decode("ascii")
            page.write(_script(content, f'type="text/plain" data-file="{file}"'))
        page.write(after)


def _script(content: str, attributes: str) -> str:
    return f"<script {attributes}>{content}</script>\n"


def _as_script_text(value: dict) -> str:
    """JSON in which no typed name can end the script element that holds it."""
    return json.dumps(value).replace("<", "\\u003c")


def _packed_scan(file: Path) -> bytes:
    """The scan on its own grid, in whole greys from 0. An MR's own values have no unit to keep."""
    volume = load_volume(file, np.float32)
    data = np.nan_to_num(volume.data)
    low, high = float(data.min()), float(data.max())
    scale = BRIGHTEST / (high - low) if high > low else 0.0
    greys = np.round((data - low) * scale).astype(np.int16)
    image = Nifti1Image(greys, volume.affine)
    return gzip.compress(image.to_bytes(), compresslevel=6)
