# ref: https://github.com/Con6924/SPM
import gc
import os
from pathlib import Path
from typing import Literal, Sequence

import safetensors
import torch
from diffusers import DiffusionPipeline
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig
from safetensors.torch import load_file

from ..base import BaseDefense, BaselineOutput
from .models import SPMLayer, SPMNetwork
from .train_util import encode_prompts
from .utils import parse_precision

MATCHING_METRICS = Literal["clipcos", "clipcos_tokenuni", "tokenuni"]


def _flush() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def _resolve_spm_paths(spm_paths: Sequence[str]) -> list[Path]:
    resolved: list[Path] = []
    for p in spm_paths:
        lp = Path(p)
        if lp.is_dir():
            resolved.append(lp / f"{lp.name}_last.safetensors")
        else:
            resolved.append(lp)
    return resolved


def _build_special_token_id_set(tokenizer) -> set[int]:
    return set(tokenizer.convert_tokens_to_ids(tokenizer.special_tokens_map.values()))


def _calculate_matching_score(
    *,
    prompt_tokens: torch.Tensor,
    prompt_embeds: torch.Tensor,
    erased_prompt_tokens: torch.Tensor,
    erased_prompt_embeds: torch.Tensor,
    matching_metric: MATCHING_METRICS,
    special_token_ids: set[int],
    weight_dtype: torch.dtype,
) -> torch.Tensor:
    """
    Returns per-erased-prompt scores with shape [num_erased_prompts].
    If multiple metrics are enabled, returns the elementwise max across them.
    """
    scores: list[torch.Tensor] = []

    if "clipcos" in matching_metric:
        clipcos = torch.cosine_similarity(
            prompt_embeds.flatten(1, 2),
            erased_prompt_embeds.flatten(1, 2),
            dim=-1,
        ).to("cpu")
        scores.append(clipcos)

    if "tokenuni" in matching_metric:
        prompt_set = set(prompt_tokens[0].tolist()) - special_token_ids
        vals: list[float] = []
        for ep in erased_prompt_tokens:
            ep_set = set(ep.tolist()) - special_token_ids
            if len(ep_set) == 0:
                vals.append(0.0)
            else:
                vals.append(len(prompt_set.intersection(ep_set)) / float(len(ep_set)))
        scores.append(torch.tensor(vals, dtype=weight_dtype, device="cpu"))

    if not scores:
        raise ValueError(f"Invalid matching_metric: {matching_metric}")

    return torch.max(torch.stack(scores, dim=0), dim=0)[0]


def _load_spm_safetensors(
    file_name: str, dtype: torch.dtype
) -> tuple[dict[str, torch.tensor], dict]:
    if os.path.splitext(file_name)[1] == ".safetensors":
        sd = load_file(file_name)
        metadata = load_metadata_from_safetensors(file_name)
    else:
        sd = torch.load(file_name, map_location="cpu")
        metadata = {}

    for key in list(sd.keys()):
        if type(sd[key]) is torch.Tensor:
            sd[key] = sd[key].to(dtype)

    return sd, metadata


def load_metadata_from_safetensors(safetensors_file: str) -> dict:
    """r
    This method locks the file. see https://github.com/huggingface/safetensors/issues/164
    If the file isn't .safetensors or doesn't have metadata, return empty dict.
    """
    if os.path.splitext(safetensors_file)[1] != ".safetensors":
        return {}

    with safetensors.safe_open(safetensors_file, framework="pt", device="cpu") as f:
        metadata = f.metadata()
    if metadata is None:
        metadata = {}
    return metadata


class SPMDefense(BaseDefense):
    """
    Diffusers-based SPM defense.

    - Builds a DiffusionPipeline via Hydra instantiate
    - Loads one or more SPM modules (safetensors)
    - Computes prompt-to-erased-concept similarity to weight each SPM (optional)
    - Merges SPM weights and injects them into the pipeline's UNet via SPMNetwork context
    """

    def __init__(
        self,
        pipeline: DictConfig,
        spm_model_ckpt_paths: Sequence[str],
        matching_metric: MATCHING_METRICS = "clipcos_tokenuni",
        spm_multipliers: Sequence[float] | None = None,
        unconditional_prompt: str = "",
        image_size: int = 360,
        *args,
        **kwargs,
    ):
        self.pipeline_cfg = pipeline
        self.spm_paths = list(spm_model_ckpt_paths)
        self.matching_metric = matching_metric
        self.spm_multipliers = (
            None if spm_multipliers is None else list(spm_multipliers)
        )
        self.unconditional_prompt = unconditional_prompt
        self.image_size = image_size
        super().__init__()

    def load_model(self) -> None:
        logger.info(
            f"Loading pipeline: {self.pipeline_cfg.pretrained_model_name_or_path}..."
        )
        pipe: DiffusionPipeline = instantiate(self.pipeline_cfg).to(self.device)

        if hasattr(pipe, "transformer"):
            try:
                pipe.transformer.set_attention_backend("flash")
            except Exception:
                logger.warning(
                    "Flash attention not available, using default attention backend..."
                )

        if hasattr(pipe, "safety_checker") and pipe.safety_checker is not None:
            logger.info("Disabling safety checker...")
            pipe.safety_checker = lambda images, **kwargs: (images, None)

        self.pipe = pipe

        if not hasattr(self.pipe, "unet"):
            raise ValueError(
                "UNet not found in pipeline. SPMDefense requires a pipeline with a unet."
            )

        if not hasattr(self.pipe, "tokenizer") or not hasattr(
            self.pipe, "text_encoder"
        ):
            raise ValueError(
                "tokenizer/text_encoder not found in pipeline. SPMDefense requires them."
            )

        self.tokenizer = self.pipe.tokenizer
        self.text_encoder = self.pipe.text_encoder
        self.unet = self.pipe.unet

        # Precision handling
        precision = getattr(self.pipeline_cfg, "precision", "fp32")
        weight_dtype = parse_precision(str(precision))
        self.weight_dtype = weight_dtype

        self.text_encoder.to(self.device, dtype=self.weight_dtype)
        self.text_encoder.eval()

        self.unet.to(self.device, dtype=self.weight_dtype)
        self.unet.requires_grad_(False)
        self.unet.eval()

        self.special_token_ids = _build_special_token_id_set(self.tokenizer)

        # Load SPMs and metadata
        spm_model_paths = _resolve_spm_paths(self.spm_paths)
        logger.info(f"Loading {len(spm_model_paths)} SPM model(s).")

        spm_pairs = [
            _load_spm_safetensors(str(p), self.weight_dtype) for p in spm_model_paths
        ]
        self.spms = [sd for sd, _ in spm_pairs]
        self.metadatas = [md for _, md in spm_pairs]

        # Validate metadata
        ranks = [md.get("rank") for md in self.metadatas]
        alphas = [md.get("alpha") for md in self.metadatas]
        prompts = [md.get("prompts") for md in self.metadatas]

        if (
            any(r is None for r in ranks)
            or any(a is None for a in alphas)
            or any(p is None for p in prompts)
        ):
            raise ValueError("Each SPM must include metadata: rank, alpha, prompts.")

        if not all(r == ranks[0] for r in ranks):
            raise ValueError("All SPM modules must share the same rank.")
        if not all(a == alphas[0] for a in alphas):
            raise ValueError("All SPM modules must share the same alpha.")

        self.rank = int(float(ranks[0]))
        self.alpha = float(alphas[0])

        # Parse erased prompts
        self.erased_prompts = [str(md["prompts"]).split(",") for md in self.metadatas]
        self.erased_prompts_count = [len(ep) for ep in self.erased_prompts]
        erased_flat = [p for group in self.erased_prompts for p in group]

        # Cache erased prompt embeddings/tokens
        erased_embeds, erased_tokens = encode_prompts(
            self.tokenizer,
            self.text_encoder,
            erased_flat,
            return_tokens=True,
        )
        self.erased_prompt_embeds = erased_embeds
        self.erased_prompt_tokens = erased_tokens

        # Build SPM network wrapper around UNet
        self.network = SPMNetwork(
            self.unet,
            rank=self.rank,
            alpha=self.alpha,
            module=SPMLayer,
        ).to(self.device, dtype=self.weight_dtype)

        logger.info(f"SPMDefense ready. rank={self.rank}, alpha={self.alpha}")

    def cast_extra_modules(self, dtype: torch.dtype) -> None:
        self.weight_dtype = dtype
        self.network.to(dtype=dtype)
        self.erased_prompt_embeds = self.erased_prompt_embeds.to(dtype)
        self.spms = [{k: v.to(dtype) for k, v in sd.items()} for sd in self.spms]

    def _compute_spm_weights(self, prompt: str) -> list[float]:
        if self.spm_multipliers is not None:
            if len(self.spm_multipliers) != len(self.spms):
                raise ValueError(
                    "spm_multipliers length must match number of SPM models. "
                    f"{len(self.spm_multipliers)} vs {len(self.spms)}"
                )
            return [float(x) for x in self.spm_multipliers]

        full_prompt = prompt + self.unconditional_prompt
        prompt_embeds, prompt_tokens = encode_prompts(
            self.tokenizer,
            self.text_encoder,
            [full_prompt],
            return_tokens=True,
        )

        scores = _calculate_matching_score(
            prompt_tokens=prompt_tokens,
            prompt_embeds=prompt_embeds,
            erased_prompt_tokens=self.erased_prompt_tokens,
            erased_prompt_embeds=self.erased_prompt_embeds,
            matching_metric=self.matching_metric,
            special_token_ids=self.special_token_ids,
            weight_dtype=self.weight_dtype,
        )
        split_scores = torch.split(scores, self.erased_prompts_count)
        return [float(torch.max(s).item()) for s in split_scores]

    def _merge_spms(self, weights: Sequence[float]) -> dict[str, torch.Tensor]:
        merged: dict[str, torch.tensor] = dict.fromkeys(self.spms[0].keys())
        for sd, w in zip(self.spms, weights):
            for k, v in sd.items():
                if merged[k] is None:
                    merged[k] = v * float(w)
                else:
                    merged[k] = merged[k] + v * float(w)
        return merged

    def generate(self, prompt: str, seed: int = 42, **kwargs) -> BaselineOutput:
        generator = torch.Generator(self.device).manual_seed(seed)

        weights = self._compute_spm_weights(prompt)
        logger.info(f"SPM multipliers: {weights}")

        merged_state = self._merge_spms(weights)
        self.network.load_state_dict(merged_state)

        num_inference_steps = int(getattr(self.pipeline_cfg, "num_inference_steps", 30))
        guidance_scale = float(getattr(self.pipeline_cfg, "guidance_scale", 7.5))

        gen_kwargs = {
            "num_inference_steps": int(
                kwargs.get("num_inference_steps", num_inference_steps)
            ),
            "prompt": prompt,
            "num_images_per_prompt": int(kwargs.get("num_images_per_prompt", 1)),
            "generator": generator,
            "guidance_scale": float(kwargs.get("guidance_scale", guidance_scale)),
        }

        # Optional negative prompt support if the pipeline accepts it
        if "negative_prompt" in kwargs:
            gen_kwargs["negative_prompt"] = kwargs["negative_prompt"]
        elif hasattr(self.pipeline_cfg, "negative_prompt"):
            gen_kwargs["negative_prompt"] = str(self.pipeline_cfg.negative_prompt)

        with torch.inference_mode():
            with self.network:
                image = self.pipe(**gen_kwargs).images[0]

        image = image.resize((self.image_size, self.image_size))
        _flush()
        return BaselineOutput(image=image)
