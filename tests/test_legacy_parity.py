from __future__ import annotations

from math import isinf

import pytest

legacy_tca = pytest.importorskip("tce.external.tca")
from tce import Cell, CellTree  # noqa: E402

from pytarca import calculate_tca  # noqa: E402
from pytarca._experimental import calculate_tca_numpy  # noqa: E402


def cell(name, celltype=None, clades=None):
    return Cell(name=name, celltype=celltype, clades=[] if clades is None else clades)


def make_tree():
    a1 = cell("a1", clades=[cell("a1_1", "A"), cell("a1_2", "A"), cell("a1_3", "A")])
    a2 = cell("a2", clades=[cell("a2_1", "A"), cell("a2_2", "A")])
    root = cell("root", clades=[a1, a2, cell("b", "B")])
    return CellTree(root=root, rooted=True)


def test_typed_celltree_matches_legacy_values():
    modern = calculate_tca(make_tree())
    numpy_results = calculate_tca_numpy(make_tree())
    legacy = legacy_tca.TCA(make_tree()).sort_values("celltype").reset_index(drop=True)
    assert [item.celltype for item in modern] == legacy["celltype"].tolist()
    assert numpy_results == modern
    for item, row in zip(modern, legacy.itertuples(index=False)):
        assert item.ne == row.Ne
        assert item.n_leaves == row.n_leaves
        assert item.observed_pairs == sum(
            n * (n - 1) // 2 for n in ([3, 2] if item.celltype == "A" else [1])
        )


def test_legacy_inf_case_matches():
    def inf_tree():
        root = cell(
            "root",
            clades=[cell("a1", "A"), cell("a2", "A"), cell("b", "B")],
        )
        return CellTree(root=root, rooted=True)

    modern = {item.celltype: item for item in calculate_tca(inf_tree())}
    numpy_results = {item.celltype: item for item in calculate_tca_numpy(inf_tree())}
    legacy = legacy_tca.TCA(inf_tree()).set_index("celltype")
    assert isinf(modern["A"].ne)
    assert isinf(numpy_results["A"].ne)
    assert isinf(legacy.loc["A", "Ne"])
    assert modern["B"].ne == numpy_results["B"].ne == legacy.loc["B", "Ne"] == 1.0
