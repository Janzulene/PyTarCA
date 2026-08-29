from __future__ import annotations

from math import inf

import pytest

from pytarca import TCA, TCAResult, analyze, calculate_tca, find_mrfas


class Node:
    def __init__(self, name=None, clades=None, celltype=None):
        self.name = name
        self.clades = [] if clades is None else list(clades)
        self.celltype = celltype


class Tree:
    def __init__(self, root):
        self.root = root


def leaf(name, celltype):
    return Node(name=name, celltype=celltype)


def group(name, celltype, count):
    return Node(name=name, clades=[leaf(f"{name}_{i}", celltype) for i in range(count)])


def result_map(results):
    return {result.celltype: result for result in results}


def test_finite_ne_and_pair_counts():
    first = group("a_first", "A", 3)
    second = group("a_second", "A", 2)
    root = Node("root", [first, second, leaf("b", "B")])

    analysis = analyze(Tree(root))
    assert [mrfa.node.name for mrfa in analysis.mrfas] == [
        "a_first",
        "a_second",
        "b",
    ]
    results = result_map(analysis.results)
    assert results["A"].n_leaves == 5
    assert results["A"].observed_pairs == 4
    assert results["A"].possible_pairs == 10
    assert results["A"].ne == 2.5
    assert results["A"].coalescent_rate == 0.4
    assert results["B"].n_leaves == 1
    assert results["B"].possible_pairs == 0
    assert results["B"].ne == 1.0
    assert results["B"].coalescent_rate is None


def test_zero_observed_pairs_give_infinity():
    root = Node("root", [leaf("a1", "A"), leaf("a2", "A"), leaf("b", "B")])
    results = result_map(calculate_tca(Tree(root)))
    assert results["A"].observed_pairs == 0
    assert results["A"].possible_pairs == 1
    assert results["A"].ne == inf


def test_mixed_sentinel_is_a_valid_real_celltype():
    root = Node("root", [leaf("a", "A"), leaf("m", "_mixed")])
    results = calculate_tca(root)
    assert [result.celltype for result in results] == ["A", "_mixed"]
    assert all(result.n_leaves == 1 for result in results)


def test_root_fixed_has_no_results_and_single_leaf_is_supported():
    root = Node("root", [leaf("a1", "A"), leaf("a2", "A")])
    assert calculate_tca(Tree(root)) == ()
    assert find_mrfas(root) == ()
    assert calculate_tca(leaf("only", "A")) == ()


def test_mrfas_keep_postorder_discovery_order_and_results_are_sorted():
    left = Node("left", [leaf("left_a", "A"), leaf("left_b", "B")])
    right_a = group("right_a", "A", 2)
    right = Node("right", [right_a, leaf("right_b", "B")])
    root = Node("root", [left, right])

    analysis = analyze(root)
    assert [mrfa.node.name for mrfa in analysis.mrfas] == [
        "left_a",
        "left_b",
        "right_a",
        "right_b",
    ]
    assert [result.celltype for result in analysis.results] == ["A", "B"]


def test_strict_false_ignores_untyped_leaves():
    root = Node("root", [group("a", "A", 2), leaf("unknown", None)])
    results = calculate_tca(root, strict=False)
    assert len(results) == 1
    assert results[0].celltype == "A"
    assert results[0].n_leaves == 2
    assert results[0].observed_pairs == 1
    with pytest.raises(ValueError, match="celltype"):
        calculate_tca(root, strict=True)


def test_strict_rejects_empty_and_non_string_celltypes():
    for value in (None, "", 3):
        with pytest.raises(ValueError, match="celltype"):
            calculate_tca(leaf("bad", value))


def test_default_analysis_does_not_modify_nodes_and_annotate_does():
    a_group = group("a_group", "A", 2)
    b_leaf = leaf("b", "B")
    root = Node("root", [a_group, b_leaf])
    nodes = [root, a_group, *a_group.clades, b_leaf]
    before = [dict(vars(node)) for node in nodes]

    analyze(Tree(root))
    assert [dict(vars(node)) for node in nodes] == before

    analyze(Tree(root), annotate=True)
    assert root._pytarca_fixed is False
    assert root._pytarca_celltype is None
    assert root._pytarca_n_leaves is None
    assert a_group._pytarca_fixed is True
    assert a_group._pytarca_celltype == "A"
    assert a_group._pytarca_n_leaves == 2
    assert all(leaf_node._pytarca_n_leaves == 1 for leaf_node in a_group.clades)


def test_deep_tree_does_not_use_recursion():
    branch = Node("branch", [leaf("a", "A"), leaf("b", "B")])
    for index in range(6000):
        branch = Node(f"chain_{index}", [branch])

    results = calculate_tca(Tree(branch))
    assert [result.celltype for result in results] == ["A", "B"]
    assert all(result.ne == 1.0 for result in results)


def test_public_alias_and_result_dataclass():
    assert TCA is calculate_tca
    result = TCAResult("A", 2.0, 5, 4, 10)
    assert result.Ne == 2.0
    assert result.coalescent_rate == 0.4
