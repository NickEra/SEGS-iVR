#!/bin/bash
# Merge trained carp components into unified PLY

python merge_and_export.py \
    --config configs/carp.yaml \
    --model_root output/carp \
    --output_dir output/carp/unified_carp \
    --iteration 30000

echo "Done. Check output/carp/unified_carp/"
