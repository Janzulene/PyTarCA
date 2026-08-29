from __future__ import annotations

from io import StringIO

import pytest

Bio = pytest.importorskip("Bio")
pd = pytest.importorskip("pandas")

from pytarca import calculate_tca  # noqa: E402
from pytarca.io import (  # noqa: E402
    annotate_celltypes,
    load_tree,
    read_newick,
    to_dataframe,
)


def leaf_names(tree):
    return [leaf.name for leaf in tree.get_terminals()]


def test_read_newick_from_text_and_file_like():
    text = "((a,b)ab,c)root;"
    text_tree = read_newick(text)
    file_tree = read_newick(StringIO(text))
    assert leaf_names(text_tree) == ["a", "b", "c"]
    assert leaf_names(file_tree) == ["a", "b", "c"]


def test_mapping_annotation_and_load_tree():
    text = "((a,b)ab,c)root;"
    tree = read_newick(text)
    returned = annotate_celltypes(tree, {"a": "A", "b": "A", "c": "B"})
    assert returned is tree
    assert [leaf.celltype for leaf in tree.get_terminals()] == ["A", "A", "B"]
    assert [result.celltype for result in calculate_tca(tree)] == ["A", "B"]

    loaded = load_tree(text, {"a": "A", "b": "A", "c": "B"})
    assert [leaf.celltype for leaf in loaded.get_terminals()] == ["A", "A", "B"]


def test_dataframe_annotation_uses_custom_columns():
    tree = read_newick("(a,b)root;")
    metadata = pd.DataFrame(
        {"id": ["a", "b"], "kind": ["left", "right"]}
    )
    annotate_celltypes(tree, metadata, name_column="id", type_column="kind")
    assert [leaf.celltype for leaf in tree.get_terminals()] == ["left", "right"]


def test_strict_metadata_names_and_duplicates():
    tree = read_newick("(a,b)root;")
    with pytest.raises(ValueError, match="exactly match"):
        annotate_celltypes(tree, {"a": "A"})
    with pytest.raises(ValueError, match="exactly match"):
        annotate_celltypes(tree, {"a": "A", "b": "B", "extra": "X"})

    duplicate_tree = read_newick("(a,a)root;")
    with pytest.raises(ValueError, match="duplicate leaf"):
        annotate_celltypes(duplicate_tree, {"a": "A"})

    with pytest.raises(ValueError, match="duplicate metadata"):
        annotate_celltypes(tree, pd.DataFrame({"cellname": ["a", "a"], "celltype": ["A", "A"]}))


def test_non_strict_missing_and_extra_metadata():
    tree = read_newick("(a,b)root;")
    annotate_celltypes(tree, {"a": "A", "extra": "X"}, strict=False)
    assert tree.find_any(name="a").celltype == "A"
    assert tree.find_any(name="b").celltype is None


def test_to_dataframe_has_legacy_ne_column_and_pair_counts():
    tree = read_newick("((a,b)ab,c)root;")
    annotate_celltypes(tree, {"a": "A", "b": "A", "c": "B"})
    # root is mixed: ab is an A MRFA and c is a B MRFA.
    frame = to_dataframe(calculate_tca(tree))
    assert list(frame.columns) == [
        "celltype",
        "Ne",
        "n_leaves",
        "observed_pairs",
        "possible_pairs",
    ]
    assert frame["celltype"].tolist() == ["A", "B"]
    assert frame.loc[frame["celltype"] == "A", "n_leaves"].item() == 2
