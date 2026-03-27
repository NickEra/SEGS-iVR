#!/bin/bash
# Merge trained carp components into unified PLY for Unity

python merge_and_export.py \
    --config configs/carp.yaml \
    --model_root output/carp \
    --output_dir output/carp/unified_carp \
    --iteration 35000 \
    --unity_format

echo "Done. Check output/carp/unified_carp/"
