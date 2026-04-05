#!/bin/bash
# Train carp components with emission mode for Unity VR deployment

DATASET_ROOT="input/carp"
OUTPUT_ROOT="output/carp"
CONFIG="configs/carp.yaml"
ITERATIONS=35000
EMISSION_START=30000

# Component list: name, tf_id, semantic_id
declare -a COMPONENTS=(
    "head:TF00:0"
    "pectoral_fin:TF01:1"
    "spinal_cord_and_ribs:TF02:2"
    "anal_fin:TF03:3"
    "ventral_fin:TF04:4"
    "dorsal_fin:TF05:5"
    "caudal_fin:TF06:6"
)

for comp in "${COMPONENTS[@]}"; do
    IFS=':' read -r name tf_id sem_id <<< "$comp"
    echo "=========================================="
    echo "Training: $name (TF=$tf_id, ID=$sem_id)"
    echo "=========================================="

    python train.py \
        -s "${DATASET_ROOT}/${tf_id}" \
        -m "${OUTPUT_ROOT}/${tf_id}/3dgs" \
        --type emission \
        --iterations $ITERATIONS \
        --emission_start_iter $EMISSION_START \
        --semantic_config $CONFIG \
        --semantic_name "$name" \
        --semantic_id $sem_id \
        --resolution 512 \
        --lambda_normal_render_depth 0.01 \
        --lambda_normal_smooth 0.005 \
        --lambda_emission_smooth 0.002

    echo "Done: $name"
    echo ""
done

echo "All components trained. Run merge_and_export.py next."
