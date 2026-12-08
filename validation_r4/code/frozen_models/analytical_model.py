"""Alias of the frozen R4 model `analytical_model` to the repository module `spectral/cycle_model.py`.

The R4 validation ran a byte copy of this model (sha256 af93ff9fb6f4bda1338e279fa98280d9eec6898dee5792b48adc84eb5b58b035). Every function and
module-level constant of that copy is identical (AST comparison) to the repository module; only comments,
the docstring, main() and output paths differ. Importing this file returns the repository module.
"""
import importlib
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT / "spectral"))
sys.modules[__name__] = importlib.import_module("cycle_model")
