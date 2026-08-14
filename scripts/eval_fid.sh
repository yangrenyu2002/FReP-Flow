#!/usr/bin/env bash
# Example fixed-condition evaluation. Run the same protocol for the CellFlux
# reference and FReP-Flow; only the generated image directory and output name
# should change.

bash scripts/evaluate_fixed_protocol.sh \
    fref-flow \
    bbbc021_paper_final_200epoch \
    /path/to/bbbc021/generated_images \
    results/paper_20260810/main/bbbc021_common_26_classes.txt \
    bbbc021_frep_flow_fixed26
