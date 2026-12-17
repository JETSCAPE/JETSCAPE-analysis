"""Read in stored data.

The reader modules are loaded on first access, so that the Parquet path (parse_ascii, skim_ascii,
parse_qn_vector) does not require pyhepmc_ng, which reader_ascii and reader_hepmc import.

.. codeauthor:: James Mulligan <james.mulligan@berkeley.edu>, UC Berkeley
.. codeauthor:: Raymond Ehlers <raymond.ehlers@cern.ch>, LBL/UCB
"""

from __future__ import annotations

import importlib
from types import ModuleType

__all__ = [
    "reader_ascii",
    "reader_base",
    "reader_hepmc",
]


def __getattr__(name: str) -> ModuleType:
    if name in __all__:
        return importlib.import_module(f"{__name__}.{name}")
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
