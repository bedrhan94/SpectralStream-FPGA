"""Alias of the frozen R4 model `hw_cost_model_r2` to the repository module `spectral/hw_memory_model.py`.

The R4 validation ran a byte copy of this model (sha256 acbd378b02c325f3c19cb681e42c3de65ce5d40e92678bec6345a47b3694523b). Every function and
module-level constant of that copy is identical (AST comparison) to the repository module; only comments,
the docstring, main() and output paths differ. Importing this file returns the repository module.
"""
import importlib
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT / "spectral"))
sys.modules[__name__] = importlib.import_module("hw_memory_model")
