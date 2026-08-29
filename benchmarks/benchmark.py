"""Benchmark PyTarCA algorithm variants in isolated worker processes.

Run from this directory (or its parent) with all temporary paths redirected
inside the export, for example::

    TMPDIR=$PWD/.tmp TMUX_TMPDIR=$PWD/.tmp/tmux \
      python benchmarks/benchmark.py --sizes 100 1000 10000 100000

The default matrix follows the release plan.  Use ``--worker`` only for the
internal subprocess protocol.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import random
import resource
import subprocess
from fractions import Fraction
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()


class Node:
    __slots__ = ("name", "clades", "celltype")

    def __init__(
        self, name: str, clades: Iterable["Node"] = (), celltype: str | None = None
    ) -> None:
        self.name = name
        self.clades = list(clades)
        self.celltype = celltype


class Tree:
    __slots__ = ("root",)

    def __init__(self, root: Node) -> None:
        self.root = root


def _type_for(index: int, n_types: int, rng: random.Random) -> str:
    # A shuffled round-robin assignment guarantees that every requested type
    # occurs while retaining a fixed-seed random-looking workload.
    return f"T{index % n_types:02d}"


def _leaves(count: int, n_types: int, rng: random.Random) -> list[Node]:
    assignments = [_type_for(index, n_types, rng) for index in range(count)]
    rng.shuffle(assignments)
    return [Node(f"leaf_{index}", celltype=kind) for index, kind in enumerate(assignments)]


def make_tree(shape: str, n_nodes: int, n_types: int, seed: int) -> Tree:
    """Build a deterministic tree with approximately ``n_nodes`` nodes."""

    rng = random.Random(seed)
    if n_nodes < 1:
        raise ValueError("n_nodes must be positive")
    if n_types < 1:
        raise ValueError("n_types must be positive")

    if shape == "wide":
        leaves = _leaves(max(1, n_nodes - 1), n_types, rng)
        return Tree(Node("root", leaves))

    if shape == "deep":
        bottom_leaves = max(2, min(64, n_nodes - 1))
        base = Node("deep_base", _leaves(bottom_leaves, n_types, rng))
        chain_length = max(0, n_nodes - bottom_leaves - 1)
        root = base
        for index in range(chain_length):
            root = Node(f"deep_{index}", [root])
        return Tree(root)

    if shape == "balanced":
        pool = _leaves(max(1, (n_nodes + 1) // 2), n_types, rng)
        counter = 0
        while len(pool) > 1:
            next_pool: list[Node] = []
            for index in range(0, len(pool), 2):
                group = pool[index : index + 2]
                if len(group) == 1:
                    next_pool.append(group[0])
                else:
                    next_pool.append(Node(f"balanced_{counter}", group))
                    counter += 1
            pool = next_pool
        return Tree(pool[0])

    if shape == "random":
        pool = _leaves(max(2, (2 * n_nodes) // 3), n_types, rng)
        counter = 0
        while len(pool) > 1:
            if len(pool) == 2:
                take = 2
            else:
                take = rng.randint(2, min(4, len(pool)))
            indices = sorted(rng.sample(range(len(pool)), take), reverse=True)
            selected = [pool.pop(index) for index in indices]
            rng.shuffle(selected)
            pool.append(Node(f"random_{counter}", selected))
            counter += 1
        return Tree(pool[0])

    raise ValueError(f"unknown shape {shape!r}")


def tree_stats(tree: Tree) -> dict[str, int]:
    """Return actual topology statistics without recursion."""

    actual_nodes = 0
    n_leaves = 0
    height = 0
    max_degree = 0
    stack = [(tree.root, 0)]
    while stack:
        node, depth = stack.pop()
        actual_nodes += 1
        height = max(height, depth)
        max_degree = max(max_degree, len(node.clades))
        if node.clades:
            stack.extend((child, depth + 1) for child in node.clades)
        else:
            n_leaves += 1
    return {
        "actual_nodes": actual_nodes,
        "n_leaves": n_leaves,
        "height": height,
        "max_degree": max_degree,
    }


def make_legacy_tree(shape: str, n_nodes: int, n_types: int, seed: int) -> Any:
    from tce import Cell, CellTree

    generic = make_tree(shape, n_nodes, n_types, seed)
    converted: dict[int, Any] = {}
    stack: list[tuple[Node, int]] = [(generic.root, 0)]
    while stack:
        node, child_index = stack[-1]
        if child_index < len(node.clades):
            stack[-1] = (node, child_index + 1)
            stack.append((node.clades[child_index], 0))
            continue
        converted[id(node)] = Cell(
            name=node.name,
            celltype=node.celltype,
            clades=[converted[id(child)] for child in node.clades],
        )
        stack.pop()
    return CellTree(root=converted[id(generic.root)], rooted=True)


def _result_signature(results: Iterable[Any]) -> list[tuple[Any, ...]]:
    signature: list[tuple[Any, ...]] = []
    for result in results:
        ne = result.ne
        signature.append(
            (
                result.celltype,
                (
                    "inf"
                    if math.isinf(ne)
                    else Fraction(result.possible_pairs, result.observed_pairs)
                    if result.observed_pairs
                    else Fraction(1, 1)
                ),
                result.n_leaves,
                result.observed_pairs,
                result.possible_pairs,
            )
        )
    return signature


def _legacy_signature(df: Any, mrfas: list[Any]) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    grouped: dict[str, list[int]] = {}
    for node in mrfas:
        grouped.setdefault(node._attrs["_celltype"], []).append(node._attrs["leaves"])
    rows: list[tuple[Any, ...]] = []
    for row in df.sort_values("celltype").itertuples(index=False):
        sizes = grouped[row.celltype]
        observed = sum(size * (size - 1) // 2 for size in sizes)
        n_leaves = sum(sizes)
        possible = n_leaves * (n_leaves - 1) // 2
        rows.append(
            (
                row.celltype,
                (
                    "inf"
                    if math.isinf(row.Ne)
                    else Fraction(possible, observed)
                    if observed
                    else Fraction(1, 1)
                ),
                n_leaves,
                observed,
                possible,
            )
        )
    return rows, [
        (node.name, node._attrs["_celltype"], node._attrs["leaves"])
        for node in mrfas
    ]


def _analysis_signature(analysis: Any) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    return _result_signature(analysis.results), [
        (mrfa.node.name, mrfa.celltype, mrfa.n_leaves) for mrfa in analysis.mrfas
    ]


def _worker(args: argparse.Namespace) -> None:
    from pytarca import analyze
    from pytarca._experimental import calculate_tca_numpy, analyze_reference

    validation_tree = make_tree(args.shape, args.size, args.n_types, args.seed)
    topology = tree_stats(validation_tree)
    expected = analyze(validation_tree)
    expected_signature = _analysis_signature(expected)
    del expected, validation_tree
    gc.collect()

    # Validate every implementation before taking timed measurements.  The
    # validation tree and all setup are outside the timed region.
    if args.method == "legacy":
        from tce.external import tca as legacy_tca

        legacy_tree = make_legacy_tree(args.shape, args.size, args.n_types, args.seed)
        legacy_df = legacy_tca.TCA(legacy_tree)
        legacy_mrfas = legacy_tca.find_mrfa_list(legacy_tree)
        candidate_signature = _legacy_signature(legacy_df, legacy_mrfas)
        del legacy_df, legacy_mrfas, legacy_tree
    elif args.method == "numpy":
        candidate_results = calculate_tca_numpy(
            make_tree(args.shape, args.size, args.n_types, args.seed)
        )
        candidate_result_signature = _result_signature(candidate_results)
        if candidate_result_signature != expected_signature[0]:
            raise AssertionError(
                "numpy disagrees with the legacy-validated TCA results: "
                f"{candidate_result_signature!r} != {expected_signature[0]!r}"
            )
        del candidate_results
        candidate_signature = expected_signature
    else:
        candidate = {
            "streaming": analyze,
            "reference": analyze_reference,
        }[args.method](make_tree(args.shape, args.size, args.n_types, args.seed))
        candidate_signature = _analysis_signature(candidate)
        del candidate
    if candidate_signature != expected_signature:
        raise AssertionError(
            f"{args.method} disagrees with the legacy-validated baseline: "
            f"{candidate_signature!r} != {expected_signature!r}"
        )
    gc.collect()

    times: list[float] = []
    for _ in range(args.repeats):
        # Build the tree before starting the clock: construction is workload
        # setup, not part of the algorithm timing.  Legacy TCA mutates its
        # input, so it receives a fresh tree on every repetition as well.
        if args.method == "legacy":
            from tce.external import tca as legacy_tca

            timed_tree = make_legacy_tree(
                args.shape, args.size, args.n_types, args.seed
            )
            started = time.perf_counter()
            legacy_tca.TCA(timed_tree)
        else:
            timed_tree = make_tree(args.shape, args.size, args.n_types, args.seed)
            method_function: Callable[[Any], Any] = {
                "streaming": analyze,
                "reference": analyze_reference,
                "numpy": calculate_tca_numpy,
            }[args.method]
            started = time.perf_counter()
            method_function(timed_tree)
        times.append(time.perf_counter() - started)

    usage = resource.getrusage(resource.RUSAGE_SELF)
    print(
        json.dumps(
            {
                "status": "ok",
                "method": args.method,
                "shape": args.shape,
                "size": args.size,
                "n_types": args.n_types,
                "seed": args.seed,
                "repeats": args.repeats,
                **topology,
                "median_wall_time_s": sorted(times)[len(times) // 2],
                "max_rss_kib": usage.ru_maxrss,
            }
        )
    )


def _parse_int_list(values: list[str]) -> list[int]:
    return [int(value) for value in values]


def _ensure_inside_export(path: Path) -> Path:
    path = path if path.is_absolute() else ROOT / path
    path = path.resolve()
    if path != ROOT and ROOT not in path.parents:
        raise ValueError(f"benchmark output must stay inside {ROOT}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _parent(args: argparse.Namespace) -> None:
    output = _ensure_inside_export(Path(args.output))
    summary_path = output.with_suffix(".json")
    methods = args.methods
    rows: list[dict[str, Any]] = []
    env = os.environ.copy()
    env.update(
        {
            "TMPDIR": str(ROOT / ".tmp"),
            "PIP_CACHE_DIR": str(ROOT / ".cache" / "pip"),
            "PYTHONPYCACHEPREFIX": str(ROOT / ".cache" / "pycache"),
            "PYTHONPATH": os.pathsep.join(
                path
                for path in [str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]
                if path
            ),
            "PYTHONHASHSEED": "0",
        }
    )
    for size in args.sizes:
        for shape in args.shapes:
            for n_types in args.types:
                for method in methods:
                    command = [
                        sys.executable,
                        str(SCRIPT),
                        "--worker",
                        "--method",
                        method,
                        "--shape",
                        shape,
                        "--size",
                        str(size),
                        "--n-types",
                        str(n_types),
                        "--seed",
                        str(args.seed),
                        "--repeats",
                        str(args.repeats),
                    ]
                    completed = subprocess.run(
                        command,
                        cwd=ROOT,
                        env=env,
                        text=True,
                        capture_output=True,
                    )
                    if completed.returncode != 0:
                        rows.append(
                            {
                                "status": "unavailable",
                                "method": method,
                                "shape": shape,
                                "size": size,
                                "n_types": n_types,
                                "seed": args.seed,
                                "repeats": args.repeats,
                                "actual_nodes": "",
                                "n_leaves": "",
                                "height": "",
                                "max_degree": "",
                                "median_wall_time_s": "",
                                "max_rss_kib": "",
                                "error": completed.stderr.strip()[-1000:],
                            }
                        )
                        continue
                    try:
                        result = json.loads(completed.stdout.strip().splitlines()[-1])
                    except (ValueError, IndexError) as exc:
                        raise RuntimeError(
                            f"invalid worker output for {method}/{shape}/{size}/{n_types}: "
                            f"{completed.stdout!r} {completed.stderr!r}"
                        ) from exc
                    rows.append(result)
                    print(
                        f"{method:9s} shape={shape:8s} size={size:7d} "
                        f"types={n_types:2d} time={result['median_wall_time_s']:.6g}s "
                        f"rss={result['max_rss_kib']} KiB",
                        flush=True,
                    )

    fieldnames = [
        "status",
        "method",
        "shape",
        "size",
        "n_types",
        "seed",
        "repeats",
        "actual_nodes",
        "n_leaves",
        "height",
        "max_degree",
        "median_wall_time_s",
        "max_rss_kib",
        "error",
    ]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    selection = select_backend(rows)
    summary = {
        "production_backend": selection["backend"],
        "rule": "numpy must be >=15% faster in at least 2/3 representative cases and use <=2x streaming RSS",
        "representative_cases": selection["representative_cases"],
        "numpy_passes": selection["numpy_passes"],
        "rows": len(rows),
        "correctness_oracle": (
            "Every legacy workload is compared field-by-field with the "
            "streaming signature before timing; all other candidates are "
            "compared with that same signature."
        ),
        "parameters": {
            "shapes": args.shapes,
            "sizes": args.sizes,
            "types": args.types,
            "seed": args.seed,
            "repeats": args.repeats,
        },
    }
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(json.dumps(summary, indent=2))


def select_backend(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply the documented NumPy-versus-streaming selection rule."""

    good = [row for row in rows if row.get("status") == "ok"]
    by_key = {
        (row["shape"], int(row["size"]), int(row["n_types"]), row["method"]): row
        for row in good
    }
    all_cases = sorted(
        {(row["shape"], int(row["size"]), int(row["n_types"])) for row in good}
    )
    shapes = ["balanced", "deep", "wide"]
    representative: list[dict[str, Any]] = []
    for shape in shapes:
        matching = [case for case in all_cases if case[0] == shape]
        if not matching:
            continue
        case = max(matching, key=lambda value: (value[1], value[2]))
        streaming = by_key.get((*case, "streaming"))
        numpy = by_key.get((*case, "numpy"))
        if streaming is None or numpy is None:
            continue
        stream_time = float(streaming["median_wall_time_s"])
        numpy_time = float(numpy["median_wall_time_s"])
        stream_rss = int(streaming["max_rss_kib"])
        numpy_rss = int(numpy["max_rss_kib"])
        speedup = 1.0 - numpy_time / stream_time if stream_time else 0.0
        rss_ok = numpy_rss <= 2 * stream_rss
        representative.append(
            {
                "shape": shape,
                "size": case[1],
                "n_types": case[2],
                "streaming_time_s": stream_time,
                "numpy_time_s": numpy_time,
                "speedup_fraction": speedup,
                "rss_ratio": numpy_rss / stream_rss if stream_rss else math.inf,
                "passes": speedup >= 0.15 and rss_ok,
            }
        )
    passes = sum(item["passes"] for item in representative)
    return {
        "backend": "numpy" if len(representative) >= 3 and passes >= 2 else "streaming",
        "representative_cases": representative,
        "numpy_passes": passes,
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--worker", action="store_true")
    result.add_argument("--method", choices=["legacy", "reference", "numpy", "streaming"])
    result.add_argument("--shape", choices=["balanced", "deep", "wide", "random"])
    result.add_argument("--size", type=int)
    result.add_argument("--n-types", type=int)
    result.add_argument("--seed", type=int, default=2025)
    result.add_argument("--repeats", type=int, default=5)
    result.add_argument(
        "--sizes", nargs="+", type=int, default=[100, 1000, 10000, 100000]
    )
    result.add_argument(
        "--types", nargs="+", type=int, default=[2, 10, 50], dest="types"
    )
    result.add_argument(
        "--shapes",
        nargs="+",
        choices=["balanced", "deep", "wide", "random"],
        default=["balanced", "deep", "wide", "random"],
    )
    result.add_argument(
        "--methods",
        nargs="+",
        choices=["legacy", "reference", "numpy", "streaming"],
        default=["legacy", "reference", "numpy", "streaming"],
    )
    result.add_argument(
        "--output",
        default="benchmarks/results/benchmark.csv",
        help="CSV path relative to the export (must remain inside it)",
    )
    return result


def main() -> None:
    args = parser().parse_args()
    if args.worker:
        if args.method is None or args.shape is None or args.size is None or args.n_types is None:
            raise SystemExit("worker requires --method, --shape, --size, and --n-types")
        _worker(args)
    else:
        _parent(args)


if __name__ == "__main__":
    main()
