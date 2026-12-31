# SEEGFellow

A desktop app that places, numbers and names the contacts of SEEG electrodes from a T1 and a
post-implant CT.

- It finds the electrodes in the CT, measures each contact on its metal, and only then
  numbers them, from the deepest outward. A contact it had to estimate is marked, and an
  electrode with something odd about it carries a warning.
- It can name the electrodes by the plan of a ROSA robot, a `.ros` file. The plan only gives
  names: contacts are still found and counted in the CT, and an electrode more than 10 mm from
  its plan stays unnamed. A name you typed stays, with the planned one beside it. The list says
  which planned electrodes were not found, and when the plan does not fit at all.
- A new case can be filled in from a patient's folder. The app looks in it for a folder or
  NIfTI file called `T1` or `rT1`, one called `CT` or `rCT`, and a `.ros` file. It takes the
  one without the `r` if both are there, and no `.ros` file if there are several. The case is
  saved in that folder, in a subfolder with the name of the case, unless you choose another.
- The list has the left electrodes, then the right ones, each from front to back. Drag one to
  change its place.
- Review mode shows the CT straightened along one electrode at a time, to check and correct
  its contacts by hand or by keyboard.
- An electrode that was missed is added by clicking its deepest contact, then its outermost. One
  that follows the wrong path is realigned by clicking those two again. Where the CT does not
  show the contacts, they can be spaced evenly between the two, and are marked as estimated.
- The T1, and any further scan such as a FLAIR, is aligned to the CT automatically or by hand.
- You type where each contact is, while you look at the three slices and the 3D view together.
  Until you do, it shows the brain region found by SynthSeg in the app, or read from a NIfTI
  file with FreeSurfer's label numbers.
- A case is a folder. Every change is saved at once. Nothing leaves the computer.
- A finished case can be exported as one HTML file that opens in a browser, to look at and not
  to change.

It is a research tool, not a medical device. Check every electrode before you rely on it.

## Run it from source

You need a Mac with Apple silicon, [uv](https://docs.astral.sh/uv/) and Node.js.

```bash
uv sync
cd app
npm ci
npm run dev
```

To try it without patient data, write a small synthetic case and open its folder in the app:

```bash
uv run python scripts/make_demo_case.py ~/seeg-demo
```

The brain regions of that case are in `~/seeg-demo-labels.nii.gz`. Load them with
Regions, "Import a segmentation file...", then align the T1 with Align, "Run automatic".
SynthSeg finds no brain in a synthetic head. A robot plan of that case is in `~/seeg-demo.ros`:
choose "Names from robot plan..." under the list.

Press `?` in the app for all keys.

## Brain region models

SynthSeg's networks are not in this repository. Convert them once from a FreeSurfer 8
installation:

```bash
uv run scripts/convert_synthseg.py --freesurfer /Applications/freesurfer/8.1.0 \
  --out models/synthseg
```

It takes a few minutes and downloads TensorFlow into an environment of its own. Without the
models the app still works, and you can import a segmentation made elsewhere, for example with
`mri_synthseg --parc --robust`.

The app looks for them in its own `models/` folder. They can also be kept in one folder outside
the app, for example on a shared drive, so that a new version of the app needs no new copy. That
folder holds `synthseg/`, copied whole. On each computer, choose it once: Diagnostics, "Choose
models folder...". The app remembers it, also after an update, and looks there first. FreeSurfer's
licence applies to the files: check it before you share them.

## Build the Mac app

To get the latest version on a Mac that has this repository, quit the app and run:

```bash
scripts/update_mac.sh
```

It pulls `main`, builds the app, puts it in Applications in place of the one there, and opens
it. The first screen and Diagnostics show the day and the commit of the build.

To build a zip for another Mac:

```bash
cd app
npm run dist
```

This writes `SEEGFellow-<version>-arm64-mac.zip` in `release/` at the top of the repository, with the engine and whatever is in
`models/`. The computer that runs it needs neither Python nor Node.

The app is not signed by a registered developer, so macOS refuses to open a downloaded copy the
first time. Try to open it, then go to System Settings, Privacy & Security, and choose Open
Anyway. Before macOS 15 you can also right-click the app and choose Open. macOS asks only once.

## Windows

### Build it

The Windows app is built on a 64-bit Windows computer with Git, [uv](https://docs.astral.sh/uv/)
and Node.js. In Command Prompt:

```bat
git clone https://github.com/emilelemoine/SEEGFellow.git
cd SEEGFellow
uv sync --frozen
npm --prefix app ci
```

To pack the models in the app, copy the folder `models/synthseg/` from the computer where you
converted them to `models\synthseg\` in the repository. It is not in Git. Without it, choose a
models folder in the app. Then run the tests and build:

```bat
uv run --frozen pytest -q -n 6
cd app
npm run dist
```

This writes `SEEGFellow-<version>-win.zip` in `release\` at the top of the repository.

### Run it

Right-click the zip and choose Extract All, into a folder of your own with a short path. Do not
start the app from inside the zip. Open `SEEGFellow.exe` in the extracted folder. The app is
not signed, so Windows SmartScreen may stop it the first time: choose More info, then Run
anyway. If it is blocked, try another folder of your own, not Downloads. If it is still
blocked, ask your IT department.

On a new computer, choose Diagnostics on the first screen. The engine version must be there, no
package may read `missing`, the models must be found and WebGL2 must be available. Copy puts
the list on the clipboard; it names no patient and no file. If it says that the engine stopped,
open Command Prompt in the extracted folder and run `resources\engine\seegfellow-engine.exe` to
see why. An engine that works prints nothing and waits; close the window.

### Share it on a drive

```
SEEGFellow\                                      on the shared drive
  Current version\SEEGFellow-0.2.0-win.zip       only the newest, with its own name
  Old versions\
  SEEGFellow-models\synthseg\                    the brain region models

C:\Users\<you>\SEEGFellow\0.2.0\SEEGFellow.exe    on each computer
```

Each person extracts the zip to their own computer and chooses the models folder once. When a zip
with a higher version is in `Current version`, the first screen says so and shows where it is. The
name of that folder and of the zip must stay as they are. For a new release, raise the version in
`app/package.json`, `pyproject.toml` and `src/seegfellow/__init__.py`, then run `uv lock` and
`npm --prefix app install`.

## Share a finished case

Click the name of the case and choose "Export viewer...". This writes one HTML file. Whoever can
open the file can see the case: put it on a shared drive and double-click it on any computer with
Edge or Chrome. It needs no installation and no network.

[`docs/demo.html`](docs/demo.html) is such a page, of a synthetic head and no patient. Download it
and open it in a browser; GitHub shows only its source.

The page shows the T1 and the added scans in three planes, the electrodes in 3D, and where each
contact is. It does not hold the CT, the robot plan or the path of the case folder. It does hold
the name of the case, the names of the scans, and the head in the scans, and it has no password.
Later changes to the case are not in it: export again over the same file.

The T1 must be aligned first. A scan whose alignment was not accepted says so on the page.

## Improve the contact finder

The corrections you make in review are saved in each case. After a change to the engine,
run it again on every reviewed case in a folder and compare:

```bash
uv run python scripts/compare_cases.py <folder of cases>
```

It prints one line per case and a total. `silent` counts electrodes that got other numbers than
the reviewed ones and carry no warning; it must be 0. A case that was used to tune the engine
shows what got worse, not how accurate the engine is.

## Tests

```bash
uv run --frozen pytest -q -n 6
cd app
npm test
npm run e2e
```

They use synthetic scans only.

## Layout

| Folder | Holds |
|---|---|
| `src/seegfellow/` | the engine, in Python: all computing |
| `app/` | the window, in Electron and React, and the page of an exported case (`src/viewer/`) |
| `scripts/` | command-line tools |
| `packaging/` | how the engine is packed |

The app starts the engine and talks to it over its standard input and output.

SEEGFellow was a 3D Slicer module before. Its last version has the tag `slicer-final`.

## Licences

SEEGFellow is under the MIT licence (`LICENSE`). Code ported from SynthSeg is under the Apache
License 2.0 (`THIRD_PARTY_NOTICES.md`). The converted models fall under FreeSurfer's licence:
check it before you pass on an app that holds them.
