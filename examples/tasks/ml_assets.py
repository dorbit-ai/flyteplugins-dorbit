"""Shared location for assets installed in the worker's Python environment."""

import sys
from pathlib import Path

ASSET_DIR = Path(sys.prefix) / "share" / "flyte-dorbit-examples"
