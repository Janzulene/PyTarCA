"""PyTarCA: a dependency-light targeting coalescent analysis package."""

from .core import (
    MRFA,
    TCA,
    TCAAnalysis,
    TCAResult,
    analyze,
    calculate_tca,
    find_mrfas,
)
from .io import annotate_celltypes, load_tree, read_newick, to_dataframe

__version__ = "0.1.0"

__all__ = [
    "MRFA",
    "TCA",
    "TCAAnalysis",
    "TCAResult",
    "analyze",
    "calculate_tca",
    "find_mrfas",
    "annotate_celltypes",
    "load_tree",
    "read_newick",
    "to_dataframe",
]
