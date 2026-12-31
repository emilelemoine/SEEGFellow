"""SEEGFellow engine: finds, numbers and names SEEG contacts."""

import os

__version__ = "0.2.0"

# onnxruntime reports its use to Microsoft unless this is set before it is imported.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"
