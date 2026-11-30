#!/bin/sh
#BSUB -q gpuv100
#BSUB -J fold_guided
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 6:00
#BSUB -R "rusage[mem=16GB]"
#BSUB -o hpc/logs/fold_guided.out
#BSUB -e hpc/logs/fold_guided.err

# Fold the real control, the unguided baseline and the guided sets (seed 42, lambda 1 and 4),
# then compare their structures:   bsub < hpc/fold_guided.sh
# Run `bash hpc/setup_env.sh` once first. A set that already has structures is not folded again.

set -eu
cd "$(dirname "$0")/.."
source hpc/env.sh

SETS="control_real gru_unguided"
for family in AcyP HPr HU; do
    for lam in 1 4; do
        SETS="$SETS gru_${family}_lambda${lam}"
    done
done

for name in $SETS; do
    if [ -d "results/eval/$name/pdb" ] && [ -n "$(ls results/eval/$name/pdb 2>/dev/null)" ]; then
        echo "== $name already folded, skipping"
        continue
    fi
    echo "== folding $name"
    uv run --group eval python eval/eval.py --samples "results/sequences/$name.csv" --fold
done

echo "== comparing structures"
uv run --group eval python eval/compare_structures.py --out results/structure_comparison_guided \
    --sets real=results/eval/control_real unguided=results/eval/gru_unguided \
           AcyP_l1=results/eval/gru_AcyP_lambda1 AcyP_l4=results/eval/gru_AcyP_lambda4 \
           HPr_l1=results/eval/gru_HPr_lambda1 HPr_l4=results/eval/gru_HPr_lambda4 \
           HU_l1=results/eval/gru_HU_lambda1 HU_l4=results/eval/gru_HU_lambda4
