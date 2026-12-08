"""Alias of the frozen R4 model `fitrpt` to the repository module `scripts/analysis/fitrpt.py`.

The R4 validation ran a byte copy of this model (sha256 35e91e15f154991da6340d30bccd0a2cf69dbd200b4e86b113844623c25e8925). Every function and
module-level constant of that copy is identical (AST comparison) to the repository module; only comments,
the docstring, main() and output paths differ. Importing this file returns the repository module.
"""
import importlib
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT / "scripts/analysis"))
sys.modules[__name__] = importlib.import_module("fitrpt")
