"""Private algorithm variants used for benchmark comparisons.

These functions are intentionally not part of PyTarCA's stable public API.
They are kept in a separate module so NumPy remains optional at runtime.
"""

from __future__ import annotations

from collections import defaultdict
from math import comb
from typing import Any

from .core import (
    MRFA,
    Node,
    TCAAnalysis,
    TCAResult,
    _celltype,
    _children,
    _get_root,
    _leaf_state,
    _make_results,
    _node_label,
    _postorder_nodes,
    _set_annotation,
    _valid_celltype,
)


def analyze_reference(
    tree: Any, *, strict: bool = True, annotate: bool = False
) -> TCAAnalysis:
    """Reference implementation using per-node states and MRFA grouping."""

    root = _get_root(tree)
    states: dict[int, tuple[bool, str | None, int]] = {}
    mrfas: list[MRFA] = []

    for node in _postorder_nodes(root):
        children = _children(node)
        if not children:
            state = _leaf_state(node, strict)
        else:
            all_fixed = True
            common_type: str | None = None
            n_leaves = 0
            fixed_children: list[tuple[Node, str, int]] = []
            for child in children:
                try:
                    child_state = states.pop(id(child))
                except KeyError as exc:  # pragma: no cover - malformed DAG
                    raise ValueError(
                        f"node {_node_label(node)} is not a tree (child state missing)"
                    ) from exc
                fixed, celltype, child_n = child_state
                if not fixed:
                    all_fixed = False
                    continue
                fixed_children.append((child, celltype, child_n))  # type: ignore[arg-type]
                n_leaves += child_n
                if common_type is None:
                    common_type = celltype
                elif common_type != celltype:
                    all_fixed = False

            if all_fixed and common_type is not None:
                state = True, common_type, n_leaves
            else:
                for child, celltype, child_n in fixed_children:
                    mrfas.append(MRFA(child, celltype, child_n))
                state = False, None, 0

        if annotate:
            _set_annotation(node, state)
        states[id(node)] = state

    states.pop(id(root), None)

    grouped: dict[str, list[MRFA]] = defaultdict(list)
    for mrfa in mrfas:
        grouped[mrfa.celltype].append(mrfa)

    results: list[TCAResult] = []
    for celltype in sorted(grouped):
        type_mrfas = grouped[celltype]
        observed = sum(comb(m.n_leaves, 2) for m in type_mrfas)
        n_leaves = sum(m.n_leaves for m in type_mrfas)
        possible = comb(n_leaves, 2)
        if possible == 0:
            ne = 1.0
        elif observed == 0:
            ne = float("inf")
        else:
            ne = possible / observed
        results.append(
            TCAResult(
                celltype=celltype,
                ne=ne,
                n_leaves=n_leaves,
                observed_pairs=observed,
                possible_pairs=possible,
            )
        )

    return TCAAnalysis(tuple(results), tuple(mrfas))


def _numpy_leaf_types(root: Node, strict: bool) -> tuple[str, ...]:
    """Validate leaves and build the fixed-width vector index."""

    leaf_types: set[str] = set()
    stack = [root]
    while stack:
        node = stack.pop()
        children = _children(node)
        if children:
            stack.extend(reversed(children))
            continue
        value = _celltype(node)
        if _valid_celltype(value):
            leaf_types.add(value)
        elif strict:
            _leaf_state(node, strict)
    return tuple(sorted(leaf_types))


def _calculate_tca_numpy(
    tree: Any, *, strict: bool, annotate: bool
) -> tuple[TCAResult, ...]:
    """Calculate every cell-type TCA at the root of one post-order pass."""

    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "calculate_tca_numpy requires NumPy; install the 'benchmark' extra"
        ) from exc

    root = _get_root(tree)
    ordered_types = _numpy_leaf_types(root, strict)
    type_to_index = {celltype: index for index, celltype in enumerate(ordered_types)}
    n_types = len(ordered_types)
    # fixed, inferred type, fixed-leaf count, all-type leaf counts, MRFA pairs
    states: dict[int, tuple[bool, str | None, int, Any, Any]] = {}

    for node in _postorder_nodes(root):
        children = _children(node)
        if not children:
            fixed, celltype, n_leaves = _leaf_state(node, strict)
            count_vector = np.zeros(n_types, dtype=np.int64)
            pair_vector = np.zeros(n_types, dtype=np.int64)
            if fixed:
                count_vector[type_to_index[celltype]] = 1
        else:
            try:
                (
                    first_fixed,
                    first_type,
                    first_n,
                    count_vector,
                    pair_vector,
                ) = states.pop(id(children[0]))
            except KeyError as exc:  # pragma: no cover - malformed DAG
                raise ValueError(
                    f"node {_node_label(node)} is not a tree (child state missing)"
                ) from exc

            all_fixed = first_fixed
            common_type = first_type if first_fixed else None
            fixed_leaves = first_n if first_fixed else 0
            for child in children[1:]:
                try:
                    child_fixed, child_type, child_n, child_count, child_pairs = (
                        states.pop(id(child))
                    )
                except KeyError as exc:  # pragma: no cover - malformed DAG
                    raise ValueError(
                        f"node {_node_label(node)} is not a tree (child state missing)"
                    ) from exc
                count_vector += child_count
                pair_vector += child_pairs
                if not child_fixed:
                    all_fixed = False
                else:
                    fixed_leaves += child_n
                    if common_type is None:
                        common_type = child_type
                    elif common_type != child_type:
                        all_fixed = False

            if all_fixed and common_type is not None:
                fixed = True
                celltype = common_type
                n_leaves = fixed_leaves
                # A pure subtree becomes one maximal candidate clade.  Replace
                # all descendant contributions with its own per-type C(n, 2).
                np.multiply(count_vector, count_vector - 1, out=pair_vector)
                pair_vector //= 2
            else:
                fixed = False
                celltype = None
                n_leaves = 0
                # For a mixed subtree, the summed child vector already equals
                # the total within-MRFA pairs below it.  Nothing else is needed.

        state = fixed, celltype, n_leaves
        if annotate:
            _set_annotation(node, state)
        states[id(node)] = (*state, count_vector, pair_vector)

    root_fixed, _root_type, _root_n, total_vector, observed_vector = states.pop(
        id(root)
    )
    if root_fixed:
        return ()

    total_leaves = {
        celltype: int(total_vector[index])
        for index, celltype in enumerate(ordered_types)
        if total_vector[index] > 0
    }
    observed_pairs = {
        celltype: int(observed_vector[index])
        for index, celltype in enumerate(ordered_types)
        if total_vector[index] > 0
    }
    return _make_results(observed_pairs, total_leaves)


def calculate_tca_numpy(
    tree: Any, *, strict: bool = True
) -> tuple[TCAResult, ...]:
    """Private NumPy TCA calculation with no intermediate MRFA list."""

    return _calculate_tca_numpy(tree, strict=strict, annotate=False)


def analyze_numpy(
    tree: Any, *, strict: bool = True, annotate: bool = False
) -> TCAAnalysis:
    """Compatibility wrapper around :func:`calculate_tca_numpy`.

    This experimental method intentionally computes only TCA results; its
    ``mrfas`` tuple is empty because avoiding that list is the optimization.
    """

    return TCAAnalysis(
        results=_calculate_tca_numpy(tree, strict=strict, annotate=annotate),
        mrfas=(),
    )


def analyze_streaming(
    tree: Any, *, strict: bool = True, annotate: bool = False
) -> TCAAnalysis:
    """Named private entry point for the production streaming variant."""

    from .core import _analyze_streaming

    return _analyze_streaming(tree, strict=strict, annotate=annotate)


# Short names are useful in the benchmark table while the descriptive names
# remain available for readers and downstream experiments.
reference = analyze_reference
numpy_type_count = calculate_tca_numpy
streaming_one_pass = analyze_streaming


__all__ = [
    "analyze_numpy",
    "analyze_reference",
    "analyze_streaming",
    "calculate_tca_numpy",
    "numpy_type_count",
    "reference",
    "streaming_one_pass",
]
