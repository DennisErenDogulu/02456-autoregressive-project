"""Score a set of generated sequences, one row per sequence.

Input is a CSV with a `sequence` column; any other column is carried through. Length is computed
from the sequence, and ids (`sample_0`, ...) are made up when absent. Novelty is measured against
`--reference` (default data/train.csv).

    uv run python eval/eval.py --samples results/sequences/mock_data.csv
    uv run --group eval python eval/eval.py --samples results/sequences/mock_data.csv --fold

Writes, into results/eval/<csv name>/ unless --out is given:

    eval.csv     one row per sample: its own columns plus the metrics below
    summary.csv  one row per set, aggregates of the columns of eval.csv
    pdb/         with --fold: one ESMFold structure per valid sample

    valid             non-empty and only the 20 standard residues
    nearest_identity  identity to the closest reference sequence; NaN for an invalid sample
    is_unique         whether the sequence appears for the first time in its own set
    mean_plddt        with --fold: ESMFold's mean per-residue confidence

A CSV with a `setting` column is grouped by it: `is_unique` compares a sample only within its
group, and summary.csv has a row per group.
"""

import argparse
from pathlib import Path

import pandas as pd

from protgen.metrics import (
    DEFAULT_TOP_K,
    read_reference,
    read_sequences,
    sequence_metrics,
    summarize,
)

ROOT = Path(__file__).resolve().parent.parent

# The sequences a generated one is called novel or memorised against: the training split, because
# that is what the model saw. data/val.csv or data/test.csv answer a different question.
DEFAULT_REFERENCE = ROOT / "data/train.csv"

# Decimals kept for nearest_identity in eval.csv. It is a ratio of two integers over an alignment
# of at most a few hundred positions, so five decimals is more than the quantity can mean; the
# rest is float noise that makes the column unreadable in a terminal or a spreadsheet.
IDENTITY_DECIMALS = 5


def shorten(path):
    """The path relative to the project root, or unchanged when it is outside the project."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def for_reading(table):
    """The table as eval.csv stores it: `setting` dropped when it has one value, rounded, sequence last."""
    if table["setting"].nunique() == 1:
        table = table.drop(columns="setting")
    table = table.round({"nearest_identity": IDENTITY_DECIMALS})
    return table[[name for name in table.columns if name != "sequence"] + ["sequence"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", required=True,
                        help="a CSV with a `sequence` column, e.g. results/sequences/mock_data.csv")
    parser.add_argument("--out", help="output directory (default: results/eval/<csv name>)")
    parser.add_argument("--reference", default=str(DEFAULT_REFERENCE),
                        help="CSV of the sequences novelty is measured against "
                             "(default: data/train.csv, what the model was trained on)")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K,
                        help=f"reference candidates aligned per sample (default: {DEFAULT_TOP_K})")
    parser.add_argument("--limit", type=int, help="only score the first N rows")
    parser.add_argument("--fold", action="store_true",
                        help="also fold every valid sample with ESMFold (needs a GPU and the eval "
                             "dependency group)")
    parser.add_argument("--cpu-only", action="store_true", help="fold on the CPU; very slow")
    parser.add_argument("--max-tokens-per-batch", type=int, default=1024)
    parser.add_argument("--chunk-size", type=int, default=64,
                        help="ESMFold axial attention chunk size (lower = less GPU memory)")
    parser.add_argument("--num-recycles", type=int, help="ESMFold recycles (default: its own, 4)")
    args = parser.parse_args()

    # A missing column or an unusable reference is a mistake in the input, not a bug: report it as
    # a message and an exit code rather than as a traceback.
    try:
        samples = read_sequences(args.samples)
        reference = read_reference(args.reference)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))

    if args.limit:
        samples = samples.head(args.limit)
    out = Path(args.out) if args.out else ROOT / "results/eval" / Path(args.samples).stem
    sets = samples["setting"].nunique()
    print(f"{len(samples)} sequences{f' in {sets} sets' if sets > 1 else ''}, against "
          f"{len(reference)} in {shorten(args.reference)}")

    table = sequence_metrics(samples, reference, top_k=args.top_k,
                             log=lambda message: print(message, flush=True))

    if args.fold:
        from protgen.metrics.fold import fold, pick_device

        valid = table[table["valid"]]
        rows = fold(zip(valid["id"], valid["sequence"]), out / "pdb",
                    device=pick_device(args.cpu_only), max_tokens=args.max_tokens_per_batch,
                    chunk_size=args.chunk_size, num_recycles=args.num_recycles,
                    log=lambda message: print(message, flush=True))
        # An invalid sample keeps its row and gets no structure, as with every other metric here.
        table = table.merge(pd.DataFrame(rows), on="id", how="left")

    out.mkdir(parents=True, exist_ok=True)
    written = for_reading(table)
    written.to_csv(out / "eval.csv", index=False)

    summary = summarize(table)
    if args.fold:
        for setting, group in table.groupby("setting", sort=False):
            summary.loc[setting, "mean_plddt"] = group["mean_plddt"].mean()
    summary.to_csv(out / "summary.csv")

    print("\n" + summary.T.to_string(float_format=lambda value: f"{value:.3f}"))
    print(f"\nWrote {shorten(out / 'eval.csv')} ({len(written)} rows, "
          f"{', '.join(written.columns)}) and {shorten(out / 'summary.csv')}")
    if args.fold:
        print(f"Structures in {shorten(out / 'pdb')}")


if __name__ == "__main__":
    main()
