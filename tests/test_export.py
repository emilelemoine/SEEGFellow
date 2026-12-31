"""The page of an exported case holds its scans as they lie, and its names as they are typed."""

import base64
import gzip
import json
import re

import numpy as np
import pytest
from nibabel.nifti1 import Nifti1Image

from seegfellow.export import DATA_MARK, write_viewer
from seegfellow.volume import Volume, load_volume, save_volume

PAGE = f"<body>{DATA_MARK}</body>"
SCAN = "scans/t1.nii.gz"


@pytest.fixture
def viewer(tmp_path):
    page = tmp_path / "viewer.html"
    page.write_text(PAGE)
    return page


def scripts(page: str) -> list[str]:
    return re.findall(r"<script[^>]*>(.*?)</script>", page, re.DOTALL)


def test_a_scan_keeps_its_grid_and_its_contrast(tmp_path, viewer):
    values = np.random.default_rng(0).gamma(2.0, 0.1, (6, 7, 8)).astype(np.float32) - 0.05
    values[0, 0, 0] = np.nan  # as SPM leaves outside a resampled scan
    affine = np.array([[-1.1, 0, 0.1, 40], [0, 0.9, 0, -30], [0.1, 0, 1.2, 5], [0, 0, 0, 1.0]])
    (tmp_path / "scans").mkdir()
    save_volume(Volume(values, affine), tmp_path / SCAN)
    out = tmp_path / "out.html"

    write_viewer(viewer, out, tmp_path, {}, [SCAN], lambda *_: None)

    packed = gzip.decompress(base64.b64decode(scripts(out.read_text())[1]))
    image = Nifti1Image.from_bytes(packed)
    stored = load_volume(tmp_path / SCAN)
    np.testing.assert_allclose(image.affine, stored.affine, atol=1e-5)
    inside = np.isfinite(values)
    greys = np.asarray(image.dataobj)
    assert np.corrcoef(greys[inside], values[inside])[0, 1] > 0.9999


def test_a_typed_name_cannot_end_the_data(tmp_path, viewer):
    out = tmp_path / "out.html"
    case = {"name": "</script><b>é"}

    write_viewer(viewer, out, tmp_path, case, [], lambda *_: None)

    assert [json.loads(script) for script in scripts(out.read_text(encoding="utf-8"))] == [case]
