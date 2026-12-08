"""Alias of the frozen R4 model `r2_cycle_model` to the repository module `scripts/analysis/cycle_model_check.py`.

The R4 validation ran a byte copy of this model (sha256 2e4076dfb32c3a8f79ee3294d4c374b7b49e3ad8b754a324d56af91f78b1c49d). Every function and
module-level constant of that copy is identical (AST comparison) to the repository module; only comments,
the docstring, main() and output paths differ. Importing this file returns the repository module.
"""
import importlib
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT / "scripts/analysis"))
sys.modules[__name__] = importlib.import_module("cycle_model_check")
