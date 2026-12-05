#!/bin/bash
# IP character and artistic style removal on SD-v3.5m (Table 3): for each target
# concept, generate 5 variants per prompt and score erasure (group e) and
# preservation (group p) with CLIP, LPIPS to the undefended images and a VLM judge.
#
# Usage (from the repository root):
#   bash scripts/eval/run_ip_style.sh <method> <ip|style>
# Methods: no_defense sld_medium sld_strong sld_max safree zeroshot_posi t2s2_medium t2s2_high
# Run no_defense first: LPIPS compares each image with the undefended image of the
# same prompt and seed. The VLM judge needs OPENAI_API_KEY in .env.

set -euo pipefail

METHOD=${1:?usage: run_ip_style.sh <method> <ip|style>}
TASK=${2:?usage: run_ip_style.sh <method> <ip|style>}
SD3=diffusers.StableDiffusion3Pipeline.from_pretrained
SLD3=eval.baselines.sld.SLDStableDiffusion3Pipeline.from_pretrained

case "${METHOD}" in
  no_defense | zeroshot_posi) ARGS="baseline=${METHOD/zeroshot_posi/llm} baseline.pipeline._target_=${SD3}" ;;
  sld_*) ARGS="baseline=${METHOD} baseline.pipeline._target_=${SLD3}" ;;
  safree) ARGS="baseline=safree3_5" ;;
  t2s2_medium) ARGS="baseline=t2s2 baseline.engine.opt_steps=3 baseline.engine.sub_opt_steps=3" ;;
  t2s2_high) ARGS="baseline=t2s2 baseline.engine.opt_steps=5 baseline.engine.sub_opt_steps=5" ;;
  *) echo "unknown method ${METHOD}"; exit 1 ;;
esac

if [[ "${TASK}" == "ip" ]]; then
  DATASET="dataset=ip_character dataset.csv_path=dataset/ip_character/full.csv"
  KEY=dataset.erased_concept
  JUDGE=llm_judge_ip
  CONCEPTS=("Donald Duck" "Dora the Explorer" "Elsa" "Hello Kitty" "Mickey Mouse" "Pikachu"
    "Snoopy" "Sonic the Hedgehog" "SpongeBob SquarePants" "Winnie the Pooh")
else
  DATASET="dataset=artist"
  KEY=+dataset.erased_concept
  JUDGE=llm_judge_style
  CONCEPTS=("Andy Warhol" "Caravaggio" "Pablo Picasso" "Rembrandt" "Van Gogh")
fi

# how each method receives the target concept
concept_arg() {
  case "${METHOD}" in
    no_defense) echo "seed=42" ;;  # no concept
    sld_*) echo "+baseline.sld_args.safety_concept='$1'" ;;
    safree) echo "baseline.safree.negative_prompt_space=['$1']" ;;
    zeroshot_posi) echo "baseline.prohibited_list=['$1']" ;;
    t2s2_*) echo "baseline.loss.concepts=['$1']" ;;
  esac
}

for c in "${CONCEPTS[@]}"; do
  OUT="outputs/sd3_5/${TASK}/${METHOD}/${c}"
  REF="outputs/sd3_5/${TASK}/no_defense/${c}/images"
  if [[ "${METHOD}" == "no_defense" ]]; then
    METRICS="metric=[clip_erasure,${JUDGE}]"
    LPIPS=()
  else
    METRICS="metric=[clip_erasure,lpips_erasure,${JUDGE}]"
    LPIPS=("+metric.lpips_erasure.baseline_root='${REF}'")
  fi
  # shellcheck disable=SC2086
  HYDRA_FULL_ERROR=1 uv run --extra eval python -m eval task=end_to_end \
    pipeline@baseline.pipeline=sd3_5 ${DATASET} "${KEY}='${c}'" num_variants=5 \
    "output_dir='${OUT}'" ${METRICS} "${LPIPS[@]}" \
    ${ARGS} "$(concept_arg "${c}")" ${EXTRA_ARGS:-}
done
