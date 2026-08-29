from __future__ import annotations

import random

from pytarca import analyze


class Node:
    def __init__(self, name, clades=(), celltype=None):
        self.name = name
        self.clades = list(clades)
        self.celltype = celltype


def random_tree(seed: int, n_leaves: int) -> Node:
    rng = random.Random(seed)
    pool = [
        Node(f"leaf_{index}", celltype=f"T{rng.randrange(4)}")
        for index in range(n_leaves)
    ]
    internal = 0
    while len(pool) > 1:
        if len(pool) == 2:
            width = 2
        else:
            width = rng.randint(2, min(5, len(pool)))
        indices = sorted(rng.sample(range(len(pool)), width), reverse=True)
        children = [pool.pop(index) for index in indices]
        rng.shuffle(children)
        pool.append(Node(f"internal_{internal}", children))
        internal += 1
    return pool[0]


def test_random_tree_invariants_with_fixed_seed():
    for seed in range(12):
        analysis = analyze(random_tree(seed, 80))
        for result in analysis.results:
            assert result.n_leaves >= 1
            assert 0 <= result.observed_pairs <= result.possible_pairs
            if result.possible_pairs == 0:
                assert result.ne == 1.0
            elif result.observed_pairs == 0:
                assert result.ne == float("inf")
            else:
                assert result.ne == result.possible_pairs / result.observed_pairs
        assert [result.celltype for result in analysis.results] == sorted(
            result.celltype for result in analysis.results
        )
