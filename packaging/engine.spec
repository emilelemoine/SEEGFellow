"""PyInstaller: the engine as a folder with one program, for the app to start."""

SOURCE = "../src/seegfellow"

analysis = Analysis(
    [f"{SOURCE}/__main__.py"],
    datas=[(f"{SOURCE}/region_names.json", "seegfellow")],
    excludes=["matplotlib", "tensorflow"],
)
program = EXE(
    PYZ(analysis.pure),
    analysis.scripts,
    exclude_binaries=True,
    name="seegfellow-engine",
    console=True,
)
COLLECT(program, analysis.binaries, analysis.datas, name="seegfellow-engine")
