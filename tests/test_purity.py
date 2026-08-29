from __future__ import annotations

from math import inf
from random import Random

import pytest

from pytarca import analyze, calculate_tca, find_mrfas
from pytarca.core import _analyze_purity, _analyze_streaming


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
    return Node(
        name=name,
        clades=[leaf(f"{name}_{index}", celltype) for index in range(count)],
    )


def result_map(results):
    return {result.celltype: result for result in results}


def random_tree(seed):
    random = Random(seed)
    forest = [leaf(f"leaf_{seed}_{index}", "ABC"[index % 3]) for index in range(24)]
    node_index = 0
    while len(forest) > 1:
        width = random.randint(2, min(4, len(forest)))
        children = forest[:width]
        forest = forest[width:]
        forest.append(Node(f"node_{seed}_{node_index}", children))
        node_index += 1
    return forest[0]


def test_purity_analyzer_at_one_matches_exact_streaming_on_all_tree_shapes():
    unary = Node("mixed", [leaf("a", "A"), leaf("b", "B")])
    for index in range(20):
        unary = Node(f"unary_{index}", [unary])

    trees = [
        Tree(Node("root", [group("a_first", "A", 3), group("a_second", "A", 2), leaf("b", "B")])),
        leaf("only", "A"),
        Node("fixed_root", [leaf("a1", "A"), leaf("a2", "A")]),
        unary,
        Node("polytomy", [leaf("a1", "A"), leaf("a2", "A"), leaf("b", "B"), leaf("c", "C")]),
        *[random_tree(seed) for seed in range(5)],
    ]

    for tree in trees:
        expected = _analyze_streaming(tree)
        for policy in ("discard", "preserve"):
            assert _analyze_purity(
                tree,
                purity_threshold=1.0,
                minority_policy=policy,
            ) == expected


def test_nonfixed_barrier_prevents_a_grandparent_from_becoming_fixed():
    qualifying = Node(
        "qualifying",
        [group("qualifying_a", "A", 9), leaf("qualifying_b", "B")],
    )
    blocked = Node("blocked", [qualifying, leaf("blocked_b", "B")])
    grandparent = Node("grandparent", [blocked, group("outer_a", "A", 10)])

    analysis = analyze(grandparent, purity_threshold=0.9, annotate=True)

    assert qualifying._pytarca_fixed is True
    assert qualifying._pytarca_celltype == "A"
    assert qualifying._pytarca_n_leaves == 9
    assert blocked._pytarca_fixed is False
    assert grandparent._pytarca_fixed is False
    assert [mrfa.node.name for mrfa in analysis.mrfas] == [
        "qualifying",
        "blocked_b",
        "outer_a",
    ]
    assert [mrfa.celltype for mrfa in analysis.mrfas] == ["A", "B", "A"]

    results = result_map(analysis.results)
    assert results["A"].n_leaves == 19
    assert results["A"].observed_pairs == 9 * 8 // 2 + 10 * 9 // 2
    assert results["A"].possible_pairs == 19 * 18 // 2
    assert results["B"].n_leaves == 1


def test_threshold_is_inclusive_at_ninety_percent():
    qualifying = Node(
        "at_threshold",
        [group("a", "A", 9), leaf("b", "B")],
    )
    exact = analyze(qualifying, purity_threshold=0.9, annotate=True)
    assert exact.mrfas == ()
    assert qualifying._pytarca_fixed is True
    assert qualifying._pytarca_celltype == "A"
    assert qualifying._pytarca_n_leaves == 9

    below = Node("below_threshold", [group("a", "A", 8), leaf("b", "B")])
    analysis = analyze(below, purity_threshold=0.9)
    assert [mrfa.node.name for mrfa in analysis.mrfas] == ["a", "b"]
    results = result_map(analysis.results)
    assert results["A"].n_leaves == 8
    assert results["A"].observed_pairs == 8 * 7 // 2
    assert results["A"].possible_pairs == 8 * 7 // 2
    assert results["A"].ne == 1.0


def test_discard_and_preserve_have_distinct_mrfas_and_tca_counts():
    near = Node("near", [group("near_a", "A", 9), leaf("near_b", "B")])
    other_b = group("other_b", "B", 2)
    root = Node("root", [near, other_b, leaf("c", "C")])

    discarded = analyze(
        root,
        purity_threshold=0.9,
        minority_policy="discard",
    )
    preserved = analyze(
        root,
        purity_threshold=0.9,
        minority_policy="preserve",
    )

    assert [(m.node.name, m.celltype, m.n_leaves) for m in discarded.mrfas] == [
        ("near", "A", 9),
        ("other_b", "B", 2),
        ("c", "C", 1),
    ]
    assert [(m.node.name, m.celltype, m.n_leaves) for m in preserved.mrfas] == [
        ("near_b", "B", 1),
        ("near", "A", 9),
        ("other_b", "B", 2),
        ("c", "C", 1),
    ]

    discarded_results = result_map(discarded.results)
    assert discarded_results["A"].n_leaves == 9
    assert discarded_results["A"].observed_pairs == 36
    assert discarded_results["A"].possible_pairs == 36
    assert discarded_results["A"].ne == 1.0
    assert discarded_results["B"].n_leaves == 2
    assert discarded_results["B"].observed_pairs == 1
    assert discarded_results["B"].possible_pairs == 1
    assert discarded_results["B"].ne == 1.0

    preserved_results = result_map(preserved.results)
    assert preserved_results["A"] == discarded_results["A"]
    assert preserved_results["B"].n_leaves == 3
    assert preserved_results["B"].observed_pairs == 1
    assert preserved_results["B"].possible_pairs == 3
    assert preserved_results["B"].ne == 3.0
    assert preserved_results["C"] == discarded_results["C"]


def test_approximate_fixed_n_leaves_only_count_the_dominant_type():
    near = Node("near", [group("a", "A", 9), leaf("contaminant", "B")])
    root = Node("root", [near, leaf("outside", "C")])

    analysis = analyze(root, purity_threshold=0.9, annotate=True)

    assert analysis.mrfas[0].node is near
    assert analysis.mrfas[0].celltype == "A"
    assert analysis.mrfas[0].n_leaves == 9
    results = result_map(analysis.results)
    assert results["A"].n_leaves == 9
    assert results["A"].observed_pairs == 36
    assert results["A"].possible_pairs == 36
    assert near._pytarca_n_leaves == 9


def test_approximate_fixed_root_does_not_emit_dominant_root_mrfa():
    root = Node("root", [group("a", "A", 9), leaf("b", "B")])

    discarded = analyze(
        root,
        purity_threshold=0.9,
        minority_policy="discard",
    )
    preserved = analyze(
        root,
        purity_threshold=0.9,
        minority_policy="preserve",
    )

    assert discarded.mrfas == ()
    assert discarded.results == ()
    assert [(m.node.name, m.celltype, m.n_leaves) for m in preserved.mrfas] == [
        ("b", "B", 1)
    ]
    assert [
        (r.celltype, r.n_leaves, r.observed_pairs, r.possible_pairs)
        for r in preserved.results
    ] == [("B", 1, 0, 0)]

    fixed_root = Node("fixed_root", [leaf("a1", "A"), leaf("a2", "A")])
    assert calculate_tca(
        fixed_root, purity_threshold=1.0, minority_policy="preserve"
    ) == ()


def test_non_strict_untyped_leaves_are_barriers_even_when_typed_purity_is_high():
    blocked = Node(
        "blocked",
        [group("inner_a", "A", 9), leaf("unknown", None)],
    )
    root = Node("root", [blocked, group("outer_a", "A", 10)])

    analysis = analyze(root, strict=False, purity_threshold=0.9, annotate=True)

    assert blocked._pytarca_fixed is False
    assert root._pytarca_fixed is False
    assert [mrfa.node.name for mrfa in analysis.mrfas] == ["inner_a", "outer_a"]
    assert result_map(analysis.results)["A"].n_leaves == 19
    with pytest.raises(ValueError, match="celltype"):
        calculate_tca(root, strict=True, purity_threshold=0.9)


@pytest.mark.parametrize(
    "threshold",
    [True, False, 0.5, 0.0, -1.0, 1.000001, float("nan"), inf, -inf, "0.9"],
)
def test_invalid_purity_thresholds_raise_value_error(threshold):
    with pytest.raises(ValueError, match="purity_threshold"):
        calculate_tca(leaf("a", "A"), purity_threshold=threshold)


@pytest.mark.parametrize("policy", ["keep", "", None, True, 1])
def test_invalid_minority_policies_raise_value_error(policy):
    with pytest.raises(ValueError, match="minority_policy"):
        calculate_tca(leaf("a", "A"), minority_policy=policy)


def test_public_helpers_forward_purity_options_and_keep_ordering():
    near = Node("near", [group("a", "A", 9), leaf("b", "B")])
    root = Node("root", [near, group("c", "C", 2), leaf("d", "D")])

    analysis = analyze(root, purity_threshold=0.9, minority_policy="preserve")
    assert find_mrfas(root, purity_threshold=0.9, minority_policy="preserve") == analysis.mrfas
    assert calculate_tca(root, purity_threshold=0.9, minority_policy="preserve") == analysis.results
    assert [result.celltype for result in analysis.results] == ["A", "B", "C", "D"]


def test_purity_path_is_iterative_for_deep_trees():
    branch = Node("mixed", [leaf("a", "A"), leaf("b", "B")])
    for index in range(6000):
        branch = Node(f"chain_{index}", [branch])

    results = calculate_tca(branch, purity_threshold=0.9)
    assert [result.celltype for result in results] == ["A", "B"]
    assert all(result.ne == 1.0 for result in results)
