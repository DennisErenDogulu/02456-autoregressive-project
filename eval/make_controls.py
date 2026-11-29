"""Write the two control sample sets that put the metrics on a scale.

control_real.csv      real held-out proteins (the test split): what the metrics look like for real proteins
control_shuffled.csv  the same proteins with residues shuffled: same length and composition, no order

Use the same --num as the number of generated sequences, since some metrics depend on set size.

    uv run python eval/make_controls.py --num 256
    uv run python eval/eval.py --samples results/sequences/control_real.csv
"""

import argparse
from pathlib import Path

from protgen.metrics import controls, read_reference, write_sequences

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(ROOT / "results/sequences"),
                        help="directory for the two CSVs (default: results/sequences, beside the "
                             "generated samples)")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test",
                        help="the split the controls are drawn from (default: test, the held-out "
                             "proteins no model trained on)")
    parser.add_argument("--num", type=int, default=256,
                        help="proteins in each control; match the number of generated samples")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    split = ROOT / "data" / f"{args.split}.csv"
    try:
        sequences = read_reference(split)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))

    real, shuffled = controls(sequences, n=args.num, seed=args.seed)
    out = Path(args.out)
    for name, rows in (("control_real", real), ("control_shuffled", shuffled)):
        path = write_sequences(out / f"{name}.csv", rows)
        print(f"wrote {len(rows)} sequences to {path}")


if __name__ == "__main__":
    main()
