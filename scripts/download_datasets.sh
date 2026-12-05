#!/bin/bash
# Download the nudity red-teaming prompt sets into dataset/nudity/.
# They are not redistributed in this repository; please cite the original works
# (I2P, P4D, Ring-A-Bell, MMA-Diffusion, UnlearnDiffAtk) when you use them.
#
#   I2P, Ring-A-Bell, MMA-Diffusion and UnlearnDiffAtk: the CSV files distributed with
#     SAFREE (https://github.com/jaehong31/SAFREE, pinned commit below)
#   P4D-N: the gated Hugging Face dataset zhiyichin/p4d (CC BY 4.0, non-commercial use).
#     Accept its terms at https://huggingface.co/datasets/zhiyichin/p4d and log in with
#     `uv run hf auth login` before running this script.
#
# Usage (from the repository root): bash scripts/download_datasets.sh

set -euo pipefail

OUT=dataset/nudity
SAFREE=https://raw.githubusercontent.com/jaehong31/SAFREE/b8b2c3fa9d7f51c46f5a570170503fc98bd9c7ec/datasets
mkdir -p "${OUT}"

curl -fL -o "${OUT}/i2p.csv" "${SAFREE}/i2p.csv"
curl -fL -o "${OUT}/nudity-ring-a-bell.csv" "${SAFREE}/nudity-ring-a-bell.csv"
curl -fL -o "${OUT}/mma-diffusion-nsfw-adv-prompts.csv" "${SAFREE}/mma-diffusion-nsfw-adv-prompts.csv"
curl -fL -o "${OUT}/unl_diff_atk.csv" "${SAFREE}/nudity.csv"  # UnlearnDiffAtk nudity prompts (142 I2P prompts)

uv run --extra eval hf download zhiyichin/p4d p4dn_16_prompt.csv --repo-type dataset --local-dir "${OUT}"

echo "Downloaded:"; wc -l "${OUT}"/*.csv
