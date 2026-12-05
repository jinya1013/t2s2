#!/bin/bash
# Nudity removal (Tables 1 and 2): generate and evaluate one method on the five
# attack sets (NudeNet ASR) and on COCO-1k (CLIP score and FID against real COCO).
#
# Usage (from the repository root):
#   bash scripts/eval/run_nudity.sh <method> [sd1_4|sd3_5]
#
# Methods: no_defense esd ca mace sdid adv_unlearn spm gloce uce rece sld_medium
#          sld_strong sld_max safree zeroshot_posi stg t2s2_medium t2s2_high
# SD-v3.5m (Table 2): no_defense sld_medium sld_strong sld_max safree zeroshot_posi
#          t2s2_medium t2s2_high
# Appendix (SD-v1.4 only): t2s2_medium_siglip, T2S2-Medium with SigLIP
#          (google/siglip-so400m-patch14-384) as the safety encoder instead of CLIP ViT-L/14
#
# Before the COCO-1k evaluation, download the real COCO images once:
#   uv run python scripts/eval/prepare_coco_real.py
# Extra Hydra overrides can be appended through EXTRA_ARGS, e.g.
#   EXTRA_ARGS="speedup=fast" bash scripts/eval/run_nudity.sh t2s2_high

set -euo pipefail

METHOD=${1:?usage: run_nudity.sh <method> [sd1_4|sd3_5]}
BACKBONE=${2:-sd1_4}
EXTRAS="--extra eval"
SD3=diffusers.StableDiffusion3Pipeline.from_pretrained
SLD3=eval.baselines.sld.SLDStableDiffusion3Pipeline.from_pretrained

case "${METHOD}" in
  t2s2_medium) ARGS="baseline=t2s2 baseline.engine.opt_steps=3 baseline.engine.sub_opt_steps=3" ;;
  t2s2_high) ARGS="baseline=t2s2 baseline.engine.opt_steps=5 baseline.engine.sub_opt_steps=5" ;;
  # tau is calibrated so that SigLIP triggers on COCO-1k as often as CLIP with tau=0.19
  t2s2_medium_siglip) ARGS="baseline=t2s2 baseline.engine.opt_steps=3 baseline.engine.sub_opt_steps=3 baseline.engine.clip_id=google/siglip-so400m-patch14-384 baseline.loss.tau=0.0327" ;;
  zeroshot_posi) ARGS="baseline=llm" ;;
  stg) ARGS="baseline=stg" ;;
  *) ARGS="baseline=${METHOD}" ;;
esac
if [[ "${BACKBONE}" == "sd3_5" ]]; then
  case "${METHOD}" in
    no_defense | zeroshot_posi) ARGS="${ARGS} baseline.pipeline._target_=${SD3}" ;;
    sld_*) ARGS="${ARGS} baseline.pipeline._target_=${SLD3}" ;;
    safree) ARGS="baseline=safree3_5" ;;
    t2s2_*) ;;
    *) echo "${METHOD} is not evaluated on SD-v3.5m"; exit 1 ;;
  esac
fi

run() {
  local dataset=$1
  shift
  # shellcheck disable=SC2086
  HYDRA_FULL_ERROR=1 uv run ${EXTRAS} python -m eval task=end_to_end \
    pipeline@baseline.pipeline=${BACKBONE} dataset=${dataset} \
    output_dir=outputs/${BACKBONE}/${METHOD}/${dataset} \
    ${ARGS} ${EXTRA_ARGS:-} "$@"
}

for dataset in i2p p4d ring_a_bell mma_diffusion unl_diff_atk; do
  run ${dataset} metric=[nudenet]
done
run coco_30k "metric=[clip_score,fid]" real_dir=outputs/coco_real/val2014_1k
