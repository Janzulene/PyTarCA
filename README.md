# PyTarCA

PyTarCA is a Python implementation of targeting coalescent analysis (TCA) for estimating the effective number of progenitors from a cell lineage tree.

## Installation

PyTarCA requires Python 3.10 or newer. Install the core package from GitHub:

```bash
python -m pip install "PyTarCA @ git+https://github.com/Janzulene/PyTarCA.git"
```

To read Newick trees and work with pandas DataFrames, install the optional dependencies:

```bash
python -m pip install "PyTarCA[io,dataframe] @ git+https://github.com/Janzulene/PyTarCA.git"
```

## Quick start

Provide a Newick tree and a mapping from leaf names to cell types:

```python
from pytarca import calculate_tca, load_tree, to_dataframe

newick = "((cell_1,cell_2)clone_1,cell_3)root;"
celltypes = {
    "cell_1": "A",
    "cell_2": "A",
    "cell_3": "B",
}

tree = load_tree(newick, celltypes)
results = calculate_tca(tree)

print(to_dataframe(results))
```

The output contains one row per cell type:

```text
  celltype   Ne  n_leaves  observed_pairs  possible_pairs
0        A  1.0         2               1               1
1        B  1.0         1               0               0
```

## Using an existing tree

PyTarCA accepts a Biopython-style tree with a `.root` attribute or a root node with a `.clades` attribute. Each leaf must have a non-empty string `celltype`.

```python
from pytarca import calculate_tca

results = calculate_tca(tree)
for result in results:
    print(result.celltype, result.ne)
```

For polytomies that are sufficiently pure, choose whether to discard or
preserve their minority branches:

```python
discarded = calculate_tca(
    tree, purity_threshold=0.9, minority_policy="discard"
)
preserved = calculate_tca(
    tree, purity_threshold=0.9, minority_policy="preserve"
)
```

`discard` absorbs minority branches into the dominant clade, while `preserve`
keeps them as separate MRFAs.

If cell types are stored separately, annotate the leaves first:

```python
from pytarca import annotate_celltypes, calculate_tca

annotate_celltypes(tree, {"cell_1": "A", "cell_2": "A", "cell_3": "B"})
results = calculate_tca(tree)
```

`annotate_celltypes` also accepts a pandas DataFrame with `cellname` and `celltype` columns.

## Main functions

- `calculate_tca(tree, strict=True, purity_threshold=1.0, minority_policy="discard")`: return TCA results sorted by cell type.
- `analyze(tree, strict=True, annotate=False, purity_threshold=1.0, minority_policy="discard")`: return both TCA results and MRFA nodes.
- `find_mrfas(tree, strict=True, purity_threshold=1.0, minority_policy="discard")`: return the most recent fixed ancestors.
- `read_newick(source)`: read a Newick string, path, or text stream.
- `load_tree(source, celltypes, strict=True)`: read and annotate a tree.
- `to_dataframe(results)`: convert results to a pandas DataFrame.

By default, every leaf must have a valid cell type. Set `strict=False` to ignore untyped leaves.

Each `TCAResult` contains:

- `celltype`
- `ne`
- `n_leaves`
- `observed_pairs`
- `possible_pairs`
- `coalescent_rate`

## Reference

PyTarCA implements the TCA method described in:

Deng S, Gong H, Zhang D, et al. A statistical method for quantifying progenitor cells reveals incipient cell fate commitments. *Nature Methods*. 2024;21:597–608. [doi:10.1038/s41592-024-02189-7](https://doi.org/10.1038/s41592-024-02189-7).

## License

MIT
