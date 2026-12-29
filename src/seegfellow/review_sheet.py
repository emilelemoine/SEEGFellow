"""Images for judging a placement by eye. Needs matplotlib, which is not shipped."""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import hsv_to_rgb
from matplotlib.figure import Figure
from scipy import ndimage

from seegfellow.contacts import propose_electrodes
from seegfellow.model import (
    FLAG_COUNT,
    FLAG_FEW,
    FLAG_GAP,
    FLAG_MERGED,
    FLAG_NEAR,
    FLAG_UNEVEN,
    Electrode,
    PlacementParams,
)
from seegfellow.path import Path3D
from seegfellow.shafts import unowned_spots
from seegfellow.spots import Spot
from seegfellow.straighten import straighten
from seegfellow.volume import Volume, load_volume

FLAG_WORDS = {
    FLAG_GAP: "contact estimated in a gap",
    FLAG_MERGED: "merged metal",
    FLAG_UNEVEN: "uneven spacing",
    FLAG_COUNT: "typed count differs from the CT",
    FLAG_FEW: "fewer than 4 contacts",
    FLAG_NEAR: "another electrode within 2 mm",
}
GREY_RANGE_HU = (0.0, 3071.0)
AIR_HU = -1024.0
BACKGROUND = "black"
TEXT = "#d7d9de"
QUIET_TEXT = "#7d828c"
MEASURED = "white"
ESTIMATED = "#ff9f1c"
UNOWNED = "yellow"

SHEET_MARGIN_MM = 15.0  # shown before contact 1 and past the last contact
SHEET_HALF_WIDTH_MM = 6.0
SHEET_MM_PER_PX = 0.2
SLAB_MM = 2.0
TICK_MM = 1.5
NUMBER_ROOM_MM = 4.0
SCALE_BAR_MM = 10.0
INCHES_PER_MM = 0.14
MIN_SHEET_INCHES = 9.0  # room for the title of a short electrode
DPI = 120

OVERVIEW_MM_PER_PX = 0.6
OVERVIEW_PANEL_INCHES = 7.0
GOLDEN_RATIO = 0.618034
HUE_START, HUE_SPAN = 0.25, 0.83  # leaves out yellow, which marks unowned spots


def write_electrode_sheet(ct: Volume, electrode: Electrode, label: str, out: Path) -> None:
    """Four strips along the electrode, deep end left: planes u and v, each plain then marked."""
    path = Path3D(np.array(electrode.path))
    positions = np.array([contact.position for contact in electrode.contacts]).reshape(-1, 3)
    contact_s, _ = path.project(positions)
    shown = contact_s if len(contact_s) else (0.0, path.length_mm)
    start, end = shown[0] - SHEET_MARGIN_MM, shown[-1] + SHEET_MARGIN_MM
    block = straighten(ct, path, start, end, SHEET_HALF_WIDTH_MM, SHEET_MM_PER_PX, AIR_HU)
    middle = block.data.shape[1] // 2
    reach = round(SLAB_MM / 2 / SHEET_MM_PER_PX)
    slab = slice(middle - reach, middle + reach + 1)
    strips = {"u": block.data[:, :, slab].max(axis=2), "v": block.data[:, slab, :].max(axis=1)}

    height_mm = 2 * (SHEET_HALF_WIDTH_MM + NUMBER_ROOM_MM)
    width = max((end - start) * INCHES_PER_MM, MIN_SHEET_INCHES)
    figure = Figure(
        figsize=(width, 4 * height_mm * INCHES_PER_MM + 0.6),
        facecolor=BACKGROUND,
        layout="constrained",
    )
    figure.suptitle(_sheet_title(electrode, label), color=TEXT, fontsize=12)
    axes = figure.subplots(4, 1)
    for pair, (plane, strip) in zip(axes.reshape(2, 2), strips.items(), strict=True):
        for ax in pair:
            _draw_strip(ax, strip, start, end, f"plane {plane}")
        _draw_contact_ticks(pair[1], electrode, contact_s)
    _draw_scale_bar(axes[-1], end)
    figure.savefig(out, dpi=DPI, facecolor=BACKGROUND)


def write_overview(
    ct: Volume,
    electrodes: Sequence[Electrode],
    labels: Sequence[str],
    unowned: Sequence[Spot],
    out: Path,
) -> None:
    """Projections of the CT along world R, A and S with all paths and unowned spots."""
    data, low, high = _world_aligned(ct)
    figure = Figure(
        figsize=(3 * OVERVIEW_PANEL_INCHES, OVERVIEW_PANEL_INCHES),
        facecolor=BACKGROUND,
        layout="constrained",
    )
    rings = np.array([spot.position for spot in unowned]).reshape(-1, 3)
    for ax, (along, across, up) in zip(
        figure.subplots(1, 3), ((0, 1, 2), (1, 0, 2), (2, 0, 1)), strict=True
    ):
        extent = (low[across], high[across], low[up], high[up])
        _show(ax, data.max(axis=along).T, extent)
        for i, (electrode, label) in enumerate(zip(electrodes, labels, strict=True)):
            line = np.array(electrode.path)
            colour = _electrode_colour(i)
            ax.plot(line[:, across], line[:, up], color=colour, linewidth=1)
            ax.annotate(label, line[-1, [across, up]], color=colour, fontsize=11, weight="bold")
        ax.scatter(
            rings[:, across], rings[:, up], s=70, facecolors="none", edgecolors=UNOWNED, lw=1.2
        )
        ax.set_xlabel(f"{'RAS'[across]} (mm)", color=QUIET_TEXT)
        ax.set_ylabel(f"{'RAS'[up]} (mm)", color=QUIET_TEXT)
        ax.tick_params(colors=QUIET_TEXT)
    figure.savefig(out, dpi=DPI, facecolor=BACKGROUND)


def run_case(case_dir: Path) -> Path:
    """Place every electrode in `<case_dir>/ct.nii.gz` and write a new run folder."""
    commit = _git_commit()
    run = case_dir / "placement" / "runs" / f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{commit[:7]}"
    run.mkdir(parents=True)

    started = time.perf_counter()
    params = PlacementParams()
    ct = load_volume(case_dir / "ct.nii.gz", np.float32)
    electrodes, spots = propose_electrodes(ct, params)
    electrodes.sort(key=lambda electrode: electrode.target[:2])
    labels = [f"{i:02d}" for i in range(1, len(electrodes) + 1)]
    paths = [Path3D(np.array(electrode.path)) for electrode in electrodes]
    unowned = [spots[i] for i in unowned_spots(spots, paths, params)]
    seconds = time.perf_counter() - started

    record = {
        "params": asdict(params),
        "git_commit": commit,
        "seconds": round(seconds, 1),
        "unowned_spots": len(unowned),
        "electrodes": {
            label: electrode.to_json() for label, electrode in zip(labels, electrodes, strict=True)
        },
    }
    (run / "run.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    write_overview(ct, electrodes, labels, unowned, run / "overview.png")
    for label, electrode in zip(labels, electrodes, strict=True):
        write_electrode_sheet(ct, electrode, label, run / f"electrode-{label}.png")
    return run


def _git_commit() -> str:
    """Full commit hash of this checkout, ending in `-dirty` when it has uncommitted changes."""
    command = ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"]
    here = Path(__file__).parent
    return subprocess.run(
        command, cwd=here, check=True, capture_output=True, text=True
    ).stdout.strip()


def _sheet_title(electrode: Electrode, label: str) -> str:
    estimated = sum(contact.source == "estimated" for contact in electrode.contacts)
    count = len(electrode.contacts)
    spacing = "unknown" if electrode.spacing_mm is None else f"{electrode.spacing_mm:.1f} mm"
    warnings = ", ".join(FLAG_WORDS[flag] for flag in electrode.flags) or "no warning"
    return (
        f"{label}   {count} contacts ({count - estimated} measured, {estimated} estimated)   "
        f"spacing {spacing}\n{warnings}"
    )


def _show(ax: Axes, image: np.ndarray, extent: tuple[float, float, float, float]) -> None:
    low, high = GREY_RANGE_HU
    ax.imshow(image, cmap="gray", vmin=low, vmax=high, origin="lower", extent=extent)
    ax.set_facecolor(BACKGROUND)


def _draw_strip(ax: Axes, strip: np.ndarray, start: float, end: float, name: str) -> None:
    half = SHEET_HALF_WIDTH_MM
    _show(ax, strip.T, (start, end, -half, half))
    ax.set_ylim(-half - NUMBER_ROOM_MM, half + NUMBER_ROOM_MM)
    ax.set_axis_off()
    below = -half - NUMBER_ROOM_MM / 2
    ax.text(start, below, "deep", color=QUIET_TEXT, va="center")
    ax.text(end, below, "entry", color=QUIET_TEXT, va="center", ha="right")
    ax.text(start, -below, name, color=QUIET_TEXT, va="center")


def _draw_contact_ticks(ax: Axes, electrode: Electrode, contact_s: np.ndarray) -> None:
    inner, outer = SHEET_HALF_WIDTH_MM, SHEET_HALF_WIDTH_MM + TICK_MM
    for contact, s in zip(electrode.contacts, contact_s, strict=True):
        is_estimated = contact.source == "estimated"
        colour = ESTIMATED if is_estimated else MEASURED
        style = "dashed" if is_estimated else "solid"
        ax.vlines([s, s], [inner, -outer], [outer, -inner], colors=colour, linestyles=style)
        ax.text(s, outer, str(contact.number), color=colour, ha="center", va="bottom")


def _draw_scale_bar(ax: Axes, end: float) -> None:
    y = -SHEET_HALF_WIDTH_MM - NUMBER_ROOM_MM / 2
    right = end - SCALE_BAR_MM / 2
    ax.hlines(y, right - SCALE_BAR_MM, right, colors=TEXT, linewidth=2)
    ax.text(right - SCALE_BAR_MM - 1, y, "10 mm", color=TEXT, ha="right", va="center")


def _electrode_colour(index: int) -> np.ndarray:
    hue = (HUE_START + HUE_SPAN * (index * GOLDEN_RATIO % 1)) % 1
    return hsv_to_rgb((hue, 0.65, 1.0))


def _world_aligned(ct: Volume) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The CT on a grid along world R, A, S, with the grid's lowest and highest corner in mm."""
    corners = np.array(np.meshgrid(*((0, n - 1) for n in ct.data.shape))).reshape(3, -1).T
    world = corners @ ct.affine[:3, :3].T + ct.affine[:3, 3]
    low, high = world.min(axis=0), world.max(axis=0)
    shape = tuple(int(n) for n in np.ceil((high - low) / OVERVIEW_MM_PER_PX) + 1)
    grid = np.diag([OVERVIEW_MM_PER_PX] * 3 + [1.0])
    grid[:3, 3] = low
    data = ndimage.affine_transform(
        ct.data,
        np.linalg.inv(ct.affine) @ grid,
        output_shape=shape,
        output=np.int16,
        order=1,
        cval=AIR_HU,
    )
    return data, low, low + OVERVIEW_MM_PER_PX * (np.array(shape) - 1)
