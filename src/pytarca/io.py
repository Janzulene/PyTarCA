"""Optional input/output helpers for PyTarCA.

Biopython and pandas are imported lazily so importing :mod:`pytarca` itself
never requires either optional dependency.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from io import StringIO
from pathlib import Path
from typing import Any, TextIO

from .core import TCAAnalysis, TCAResult, _get_root, _valid_celltype


def _phylo():
    try:
        from Bio import Phylo
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "read_newick requires Biopython; install the 'io' extra"
        ) from exc
    return Phylo


def _looks_like_newick(text: str) -> bool:
    stripped = text.strip()
    return ";" in stripped and ("(" in stripped or stripped.endswith(";"))


def read_newick(source: Any) -> Any:
    """Read one Newick tree from a path, text, or text file-like object.

    An already parsed tree with ``.root`` is returned unchanged for convenient
    composition with :func:`load_tree`.
    """

    if hasattr(source, "root") and hasattr(getattr(source, "root"), "clades"):
        return source

    phylo = _phylo()
    if hasattr(source, "read"):
        return phylo.read(source, "newick")

    if isinstance(source, bytes):
        source = source.decode("utf-8")

    if isinstance(source, str):
        if _looks_like_newick(source):
            return phylo.read(StringIO(source), "newick")
        try:
            path = Path(source)
            is_file = path.is_file()
        except OSError:
            is_file = False
        if not is_file:
            raise FileNotFoundError(source)
    elif isinstance(source, os.PathLike):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(str(path))
    else:
        raise TypeError(
            "source must be a Newick string, path, file-like object, or Tree"
        )

    with path.open("r", encoding="utf-8") as handle:
        return phylo.read(handle, "newick")


def _metadata_records(
    celltypes: Any, name_column: str, type_column: str
) -> dict[Any, Any]:
    if isinstance(celltypes, Mapping):
        records = list(celltypes.items())
    elif hasattr(celltypes, "columns") and hasattr(celltypes, "itertuples"):
        # Import pandas only on the DataFrame-shaped input path.
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError(
                "DataFrame annotation requires pandas; install the 'dataframe' extra"
            ) from exc
        if not isinstance(celltypes, pd.DataFrame):
            raise TypeError("celltypes must be a Mapping or pandas DataFrame")
        columns = celltypes.columns
        if name_column not in columns:
            raise ValueError(f"missing metadata column {name_column!r}")
        if type_column not in columns:
            raise ValueError(f"missing metadata column {type_column!r}")
        try:
            names = celltypes[name_column].tolist()
            values = celltypes[type_column].tolist()
        except AttributeError as exc:
            raise ValueError("metadata columns must be unique") from exc
        records = list(zip(names, values))
    else:
        raise TypeError("celltypes must be a Mapping or pandas DataFrame")

    metadata: dict[Any, Any] = {}
    for name, value in records:
        try:
            duplicate = name in metadata
        except TypeError as exc:
            raise ValueError("metadata names must be hashable") from exc
        if duplicate:
            raise ValueError(f"duplicate metadata record for leaf {name!r}")
        metadata[name] = value
    return metadata


def annotate_celltypes(
    tree: Any,
    celltypes: Mapping[str, str] | Any,
    *,
    strict: bool = True,
    name_column: str = "cellname",
    type_column: str = "celltype",
) -> Any:
    """Attach metadata cell types to tree leaves and return ``tree``.

    In strict mode leaf names must be unique strings and the metadata names
    must match the leaf-name set exactly.  In non-strict mode missing leaves
    receive ``None`` and metadata rows not present in the tree are ignored.
    """

    metadata = _metadata_records(celltypes, name_column, type_column)
    root = _get_root(tree)
    # Importing the private traversal helper avoids depending on a concrete
    # Biopython/tce class while retaining the package's iterative traversal.
    from .core import _children, _postorder_nodes

    leaves = [node for node in _postorder_nodes(root) if not _children(node)]
    names = [getattr(node, "name", None) for node in leaves]

    if strict:
        if any(not isinstance(name, str) for name in names):
            raise ValueError("strict annotation requires every leaf to have a string name")
        if len(names) != len(set(names)):
            raise ValueError("tree contains duplicate leaf names")
        if any(not isinstance(name, str) for name in metadata):
            raise ValueError("strict annotation metadata names must be strings")
        tree_names = set(names)
        metadata_names = set(metadata)
        if tree_names != metadata_names:
            missing = sorted(tree_names - metadata_names)
            extra = sorted(metadata_names - tree_names)
            raise ValueError(
                f"metadata names must exactly match leaf names; missing={missing!r}, "
                f"extra={extra!r}"
            )
        invalid = [
            (name, value)
            for name, value in metadata.items()
            if not _valid_celltype(value)
        ]
        if invalid:
            raise ValueError(
                "strict annotation requires non-empty string celltypes; "
                f"invalid={invalid!r}"
            )

    for node, name in zip(leaves, names):
        try:
            value = metadata.get(name)  # type: ignore[arg-type]
        except TypeError:
            value = None
        # ``celltype`` is the conventional tce/Biopython-facing attribute;
        # the private copy also lets PyTarCA consume nodes with no such field.
        setattr(node, "celltype", value)
        setattr(node, "_pytarca_celltype", value)

    return tree


def load_tree(
    source: Any,
    celltypes: Mapping[str, str] | Any,
    *,
    strict: bool = True,
    name_column: str = "cellname",
    type_column: str = "celltype",
) -> Any:
    """Read a Newick tree and annotate its leaves in one call."""

    tree = read_newick(source)
    return annotate_celltypes(
        tree,
        celltypes,
        strict=strict,
        name_column=name_column,
        type_column=type_column,
    )


def to_dataframe(results: Any) -> Any:
    """Convert TCA results to a pandas DataFrame.

    The ``Ne`` column preserves the spelling of the original tce output;
    programmatic callers can use :attr:`TCAResult.ne` before conversion.
    """

    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "to_dataframe requires pandas; install the 'dataframe' extra"
        ) from exc

    if isinstance(results, TCAAnalysis):
        results = results.results
    rows = []
    for result in results:
        if not isinstance(result, TCAResult):
            raise TypeError("results must contain TCAResult objects")
        rows.append(
            {
                "celltype": result.celltype,
                "Ne": result.ne,
                "n_leaves": result.n_leaves,
                "observed_pairs": result.observed_pairs,
                "possible_pairs": result.possible_pairs,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "celltype",
            "Ne",
            "n_leaves",
            "observed_pairs",
            "possible_pairs",
        ],
    )


__all__ = [
    "annotate_celltypes",
    "load_tree",
    "read_newick",
    "to_dataframe",
]
