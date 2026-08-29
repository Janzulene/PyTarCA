"""Core targeting coalescent analysis implementation.

The implementation in this module deliberately depends only on the Python
standard library.  Tree objects are consumed through the small duck-typed
interface used by both Biopython and the project's ``CellTree`` objects.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Any, DefaultDict, Iterator, Sequence


Node = Any
State = tuple[bool, str | None, int]
PurityState = tuple[bool, str | None, int, dict[str, int]]
_MISSING = object()


@dataclass(frozen=True, slots=True)
class TCAResult:
    """Targeting coalescent analysis for one cell type.

    Attributes:
        celltype: The leaf annotation being analysed.
        ne: The estimated effective progenitor number.
        n_leaves: Number of leaves represented by the MRFA clades.
        observed_pairs: Sum of within-MRFA leaf pairs.
        possible_pairs: All pairs among the represented leaves.
    """

    celltype: str
    ne: float
    n_leaves: int
    observed_pairs: int
    possible_pairs: int

    @property
    def coalescent_rate(self) -> float | None:
        """Return observed/possible pairs, or ``None`` when undefined."""

        if self.possible_pairs == 0:
            return None
        return self.observed_pairs / self.possible_pairs

    @property
    def Ne(self) -> float:
        """Compatibility spelling for tabular/legacy users."""

        return self.ne


@dataclass(frozen=True, slots=True)
class MRFA:
    """A most recent fixed ancestor contributing to TCA."""

    node: Node
    celltype: str
    n_leaves: int


@dataclass(frozen=True, slots=True)
class TCAAnalysis:
    """Complete TCA output, including results and MRFA nodes."""

    results: tuple[TCAResult, ...]
    mrfas: tuple[MRFA, ...]


class _Frame:
    """A post-order traversal frame used by the streaming implementation."""

    __slots__ = (
        "node",
        "children",
        "next_child",
        "all_fixed",
        "common_type",
        "n_leaves",
        "fixed_children",
    )

    def __init__(self, node: Node) -> None:
        self.node = node
        self.children = _children(node)
        self.next_child = 0
        self.all_fixed = True
        self.common_type: str | None = None
        self.n_leaves = 0
        # These are node references, not per-node type-count arrays.  They are
        # retained only until this frame is finalized, when they become MRFA
        # output or are discarded for a fixed parent.
        self.fixed_children: list[tuple[Node, str, int]] = []


class _PurityFrame:
    """A post-order frame carrying sparse typed-leaf counts."""

    __slots__ = (
        "node",
        "children",
        "next_child",
        "all_fixed",
        "fixed_children",
        "type_counts",
    )

    def __init__(self, node: Node) -> None:
        self.node = node
        self.children = _children(node)
        self.next_child = 0
        self.all_fixed = True
        self.fixed_children: list[tuple[Node, str, int]] = []
        self.type_counts: dict[str, int] = {}


def _validate_purity_threshold(value: Any) -> float:
    """Validate and normalize a purity threshold."""

    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(
            "purity_threshold must be a real number with 0.5 < value <= 1.0"
        )
    try:
        threshold = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(
            "purity_threshold must be a real number with 0.5 < value <= 1.0"
        ) from exc
    if not isfinite(threshold) or not 0.5 < threshold <= 1.0:
        raise ValueError(
            "purity_threshold must be a real number with 0.5 < value <= 1.0"
        )
    return threshold


def _validate_minority_policy(value: Any) -> str:
    """Validate the strategy used for non-dominant fixed children."""

    if not isinstance(value, str) or value not in {"discard", "preserve"}:
        raise ValueError("minority_policy must be 'discard' or 'preserve'")
    return value


def _get_root(tree_or_root: Any) -> Node:
    """Return a root node from a Tree-like object or a node itself."""

    if tree_or_root is None:
        raise TypeError("tree must be a tree-like object or a node with .clades")

    if hasattr(tree_or_root, "root"):
        root = getattr(tree_or_root, "root")
        if root is None:
            raise ValueError("tree.root is None")
    else:
        root = tree_or_root

    # Accessing this here gives callers a useful error before traversal starts.
    if not hasattr(root, "clades"):
        raise TypeError("tree root must provide a .clades collection")
    return root


def _children(node: Node) -> Sequence[Node]:
    """Get an indexable child sequence without requiring a concrete tree type."""

    try:
        children = getattr(node, "clades")
    except AttributeError as exc:
        raise TypeError("every tree node must provide a .clades collection") from exc

    if children is None:
        return ()
    if not hasattr(children, "__len__") or not hasattr(children, "__getitem__"):
        # A generator is not required by the public contract, but materializing
        # it once makes the error-free duck-typed path unsurprising.
        children = tuple(children)
    return children


def _postorder_nodes(tree_or_root: Any) -> Iterator[Node]:
    """Yield nodes in post-order without recursion."""

    root = _get_root(tree_or_root)
    stack: list[tuple[Node, Sequence[Node], int]] = [(root, _children(root), 0)]
    while stack:
        node, children, child_index = stack[-1]
        if child_index < len(children):
            child = children[child_index]
            stack[-1] = (node, children, child_index + 1)
            stack.append((child, _children(child), 0))
        else:
            yield node
            stack.pop()


def _celltype(node: Node) -> Any:
    """Read a leaf cell type from common and package annotation attributes."""

    value = getattr(node, "celltype", _MISSING)
    if value is _MISSING or value is None:
        annotated = getattr(node, "_pytarca_celltype", _MISSING)
        if annotated is not _MISSING:
            return annotated
    return None if value is _MISSING else value


def _valid_celltype(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _node_label(node: Node) -> str:
    name = getattr(node, "name", None)
    if name is None:
        return "<unnamed leaf>"
    return repr(name)


def _leaf_state(node: Node, strict: bool) -> State:
    value = _celltype(node)
    if _valid_celltype(value):
        return True, value, 1
    if strict:
        raise ValueError(
            f"leaf {_node_label(node)} must have a non-empty string celltype; "
            f"got {value!r}"
        )
    return False, None, 0


def _set_annotation(node: Node, state: State) -> None:
    fixed, celltype, n_leaves = state
    try:
        setattr(node, "_pytarca_fixed", fixed)
        setattr(node, "_pytarca_celltype", celltype)
        setattr(node, "_pytarca_n_leaves", n_leaves if fixed else None)
    except Exception as exc:  # pragma: no cover - unusual slots-only nodes
        raise TypeError(
            "annotate=True requires nodes that allow the _pytarca_* attributes"
        ) from exc


def _consume_child(parent: _Frame, child: Node, state: State) -> None:
    fixed, celltype, n_leaves = state
    if not fixed:
        parent.all_fixed = False
        return

    parent.fixed_children.append((child, celltype, n_leaves))  # type: ignore[arg-type]
    parent.n_leaves += n_leaves
    if parent.common_type is None:
        parent.common_type = celltype
    elif parent.common_type != celltype:
        parent.all_fixed = False


def _make_results(
    observed_pairs: dict[str, int], total_leaves: dict[str, int]
) -> tuple[TCAResult, ...]:
    results: list[TCAResult] = []
    for celltype in sorted(total_leaves):
        n_leaves = total_leaves[celltype]
        possible_pairs = n_leaves * (n_leaves - 1) // 2
        observed = observed_pairs.get(celltype, 0)
        if possible_pairs == 0:
            ne = 1.0
        elif observed == 0:
            ne = float("inf")
        else:
            ne = possible_pairs / observed
        results.append(
            TCAResult(
                celltype=celltype,
                ne=ne,
                n_leaves=n_leaves,
                observed_pairs=observed,
                possible_pairs=possible_pairs,
            )
        )
    return tuple(results)


def _analyze_streaming(
    tree: Any, *, strict: bool = True, annotate: bool = False
) -> TCAAnalysis:
    """Run the production one-pass post-order algorithm."""

    root = _get_root(tree)
    mrfas: list[MRFA] = []
    observed_pairs: DefaultDict[str, int] = defaultdict(int)
    total_leaves: DefaultDict[str, int] = defaultdict(int)

    stack: list[_Frame] = [_Frame(root)]
    root_state: State | None = None

    while stack:
        frame = stack[-1]
        if frame.next_child < len(frame.children):
            child = frame.children[frame.next_child]
            frame.next_child += 1
            stack.append(_Frame(child))
            continue

        stack.pop()
        if not frame.children:
            state = _leaf_state(frame.node, strict)
        elif frame.all_fixed and frame.common_type is not None:
            state = True, frame.common_type, frame.n_leaves
        else:
            for child, celltype, n_leaves in frame.fixed_children:
                mrfas.append(MRFA(child, celltype, n_leaves))
                observed_pairs[celltype] += n_leaves * (n_leaves - 1) // 2
                total_leaves[celltype] += n_leaves
            state = False, None, 0

        if annotate:
            _set_annotation(frame.node, state)

        if stack:
            _consume_child(stack[-1], frame.node, state)
        else:
            root_state = state

    # Keeping this local makes the root-fixed behavior explicit: a fixed root
    # contributes no MRFA, so the accumulators remain empty.
    del root_state
    return TCAAnalysis(
        results=_make_results(dict(observed_pairs), dict(total_leaves)),
        mrfas=tuple(mrfas),
    )


def _record_mrfa(
    mrfas: list[MRFA],
    observed_pairs: DefaultDict[str, int],
    total_leaves: DefaultDict[str, int],
    node: Node,
    celltype: str,
    n_leaves: int,
) -> None:
    """Append one MRFA and update its aggregate TCA counts."""

    mrfas.append(MRFA(node, celltype, n_leaves))
    observed_pairs[celltype] += n_leaves * (n_leaves - 1) // 2
    total_leaves[celltype] += n_leaves


def _consume_purity_child(
    parent: _PurityFrame, child: Node, state: PurityState
) -> None:
    """Merge a child purity state into its still-open parent frame."""

    fixed, celltype, n_leaves, type_counts = state
    for child_type, child_count in type_counts.items():
        parent.type_counts[child_type] = (
            parent.type_counts.get(child_type, 0) + child_count
        )
    if not fixed:
        # A non-fixed child is a permanent barrier: no ancestor may become
        # fixed by considering only the typed leaves that happen to remain.
        parent.all_fixed = False
        return
    assert celltype is not None
    parent.fixed_children.append((child, celltype, n_leaves))


def _analyze_purity(
    tree: Any,
    *,
    strict: bool = True,
    annotate: bool = False,
    purity_threshold: float = 1.0,
    minority_policy: str = "discard",
) -> TCAAnalysis:
    """Analyze purity-aware fixed clades with an iterative post-order pass.

    Unlike the production exact path, each frame carries all valid typed-leaf
    counts below it.  A node can become fixed only when every direct child is
    fixed and its dominant type reaches ``purity_threshold``.  Non-fixed
    states remain barriers when they are passed to ancestors.
    """

    threshold = _validate_purity_threshold(purity_threshold)
    policy = _validate_minority_policy(minority_policy)
    root = _get_root(tree)
    mrfas: list[MRFA] = []
    observed_pairs: DefaultDict[str, int] = defaultdict(int)
    total_leaves: DefaultDict[str, int] = defaultdict(int)

    stack: list[_PurityFrame] = [_PurityFrame(root)]
    while stack:
        frame = stack[-1]
        if frame.next_child < len(frame.children):
            child = frame.children[frame.next_child]
            frame.next_child += 1
            stack.append(_PurityFrame(child))
            continue

        stack.pop()
        if not frame.children:
            fixed, celltype, n_leaves = _leaf_state(frame.node, strict)
            type_counts: dict[str, int] = {}
            if fixed:
                assert celltype is not None
                type_counts[celltype] = 1
            state: PurityState = fixed, celltype, n_leaves, type_counts
        else:
            type_counts = dict(frame.type_counts)
            if frame.all_fixed and type_counts:
                dominant_type, dominant_count = max(
                    type_counts.items(), key=lambda item: item[1]
                )
                total_typed = sum(type_counts.values())
                if dominant_count / total_typed >= threshold:
                    state = True, dominant_type, dominant_count, type_counts
                    if policy == "preserve":
                        for child, child_type, child_n_leaves in (
                            frame.fixed_children
                        ):
                            if child_type != dominant_type:
                                _record_mrfa(
                                    mrfas,
                                    observed_pairs,
                                    total_leaves,
                                    child,
                                    child_type,
                                    child_n_leaves,
                                )
                else:
                    state = False, None, 0, type_counts
                    for child, child_type, child_n_leaves in frame.fixed_children:
                        _record_mrfa(
                            mrfas,
                            observed_pairs,
                            total_leaves,
                            child,
                            child_type,
                            child_n_leaves,
                        )
            else:
                state = False, None, 0, type_counts
                for child, child_type, child_n_leaves in frame.fixed_children:
                    _record_mrfa(
                        mrfas,
                        observed_pairs,
                        total_leaves,
                        child,
                        child_type,
                        child_n_leaves,
                    )

        if annotate:
            _set_annotation(frame.node, (state[0], state[1], state[2]))

        if stack:
            _consume_purity_child(stack[-1], frame.node, state)

    return TCAAnalysis(
        results=_make_results(dict(observed_pairs), dict(total_leaves)),
        mrfas=tuple(mrfas),
    )


def analyze(
    tree: Any,
    *,
    strict: bool = True,
    annotate: bool = False,
    purity_threshold: float = 1.0,
    minority_policy: str = "discard",
) -> TCAAnalysis:
    """Analyze a tree with targeting coalescent analysis.

    ``tree`` may be a tree with a ``.root`` attribute or a root node with a
    ``.clades`` attribute.  In strict mode every leaf must carry a non-empty
    string ``celltype``.  Non-strict mode treats invalid/untyped leaves as
    unresolved branches that do not contribute to the result.
    """

    threshold = _validate_purity_threshold(purity_threshold)
    policy = _validate_minority_policy(minority_policy)
    if threshold == 1.0:
        # Keep the established exact implementation as the default execution
        # path; purity bookkeeping is only needed for relaxed thresholds.
        return _analyze_streaming(tree, strict=strict, annotate=annotate)
    return _analyze_purity(
        tree,
        strict=strict,
        annotate=annotate,
        purity_threshold=threshold,
        minority_policy=policy,
    )


def find_mrfas(
    tree: Any,
    *,
    strict: bool = True,
    purity_threshold: float = 1.0,
    minority_policy: str = "discard",
) -> tuple[MRFA, ...]:
    """Return MRFAs in their post-order discovery order."""

    return analyze(
        tree,
        strict=strict,
        purity_threshold=purity_threshold,
        minority_policy=minority_policy,
    ).mrfas


def calculate_tca(
    tree: Any,
    *,
    strict: bool = True,
    purity_threshold: float = 1.0,
    minority_policy: str = "discard",
) -> tuple[TCAResult, ...]:
    """Calculate one result for each cell type, sorted by cell type."""

    return analyze(
        tree,
        strict=strict,
        purity_threshold=purity_threshold,
        minority_policy=minority_policy,
    ).results


# Preserve the spelling used by the original project without adding a second
# implementation or a method-selection argument to the public API.
TCA = calculate_tca


__all__ = [
    "MRFA",
    "TCA",
    "TCAAnalysis",
    "TCAResult",
    "analyze",
    "calculate_tca",
    "find_mrfas",
]
