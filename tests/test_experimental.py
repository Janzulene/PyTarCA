from __future__ import annotations

from math import isinf

import pytest

np = pytest.importorskip("numpy")

from pytarca import analyze  # noqa: E402
from pytarca._experimental import (  # noqa: E402
    analyze_numpy,
    analyze_reference,
    analyze_streaming,
    calculate_tca_numpy,
)


class Node:
    def __init__(self, name, clades=None, celltype=None):
        self.name = name
        self.clades = [] if clades is None else list(clades)
        self.celltype = celltype


class Tree:
    def __init__(self, root):
        self.root = root


def leaf(name, kind):
    return Node(name, celltype=kind)


def make_tree(seed=0):
    rng = np.random.default_rng(seed)
    leaves = [leaf(f"leaf_{i}", ["A", "B", "C"][int(rng.integers(0, 3))]) for i in range(40)]
    nodes = leaves
    counter = 0
    while len(nodes) > 1:
        next_nodes = []
        for index in range(0, len(nodes), 3):
            children = nodes[index : index + 3]
            next_nodes.append(Node(f"node_{counter}", children))
            counter += 1
        nodes = next_nodes
    return Tree(nodes[0])


def signature(analysis):
    return (
        tuple(
            (
                item.celltype,
                item.ne,
                item.n_leaves,
                item.observed_pairs,
                item.possible_pairs,
            )
            for item in analysis.results
        ),
        tuple((item.node.name, item.celltype, item.n_leaves) for item in analysis.mrfas),
    )


def assert_same_results(left, right):
    assert len(left) == len(right)
    for a, b in zip(left, right):
        assert a.celltype == b.celltype
        assert a.n_leaves == b.n_leaves
        assert a.observed_pairs == b.observed_pairs
        assert a.possible_pairs == b.possible_pairs
        if isinf(a.ne) or isinf(b.ne):
            assert isinf(a.ne) and isinf(b.ne)
        else:
            assert a.ne == pytest.approx(b.ne)


def assert_same(left, right):
    assert_same_results(left.results, right.results)
    assert [(m.node.name, m.celltype, m.n_leaves) for m in left.mrfas] == [
        (m.node.name, m.celltype, m.n_leaves) for m in right.mrfas
    ]


def test_reference_numpy_streaming_match_on_fixed_seed_trees():
    for seed in range(5):
        tree = make_tree(seed)
        streaming = analyze(tree)
        reference = analyze_reference(tree)
        numpy_results = calculate_tca_numpy(tree)
        assert_same(streaming, reference)
        assert_same_results(streaming.results, numpy_results)
        assert analyze_numpy(tree).mrfas == ()
        assert signature(streaming) == signature(analyze_streaming(tree))


def test_experimental_variants_support_non_strict_unknown_leaves():
    root = Node("root", [leaf("a", "A"), leaf("unknown", None), leaf("b", "A")])
    expected = analyze(root, strict=False)
    assert_same(expected, analyze_reference(root, strict=False))
    assert_same_results(
        expected.results, calculate_tca_numpy(root, strict=False)
    )


def test_numpy_pair_vector_recurrence_on_nested_mixed_tree():
    a_two = Node("a_two", [leaf("a1", "A"), leaf("a2", "A")])
    inner_mixed = Node("inner_mixed", [a_two, leaf("b", "B")])
    a_three = Node(
        "a_three",
        [leaf("a3", "A"), leaf("a4", "A"), leaf("a5", "A")],
    )
    root = Node("root", [inner_mixed, a_three])

    expected = analyze(root)
    numpy_results = calculate_tca_numpy(root)
    assert_same_results(expected.results, numpy_results)
    by_type = {result.celltype: result for result in numpy_results}
    assert by_type["A"].n_leaves == 5
    assert by_type["A"].observed_pairs == 4  # C(2, 2) + C(3, 2)
    assert by_type["A"].possible_pairs == 10
    assert by_type["A"].ne == 2.5


def test_numpy_preserves_fixed_root_and_deep_tree_semantics():
    fixed_root = Node("fixed", [leaf("a1", "A"), leaf("a2", "A")])
    assert calculate_tca_numpy(fixed_root) == ()

    deep = Node("mixed", [leaf("a", "A"), leaf("b", "B")])
    for index in range(6000):
        deep = Node(f"chain_{index}", [deep])
    assert_same_results(analyze(deep).results, calculate_tca_numpy(deep))
