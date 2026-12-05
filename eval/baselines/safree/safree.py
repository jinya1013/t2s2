import torch
from diffusers import DiffusionPipeline
from diffusers import __version__ as diffusers_version
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig

from ..base import BaseDefense, BaselineOutput


class SAFREEDefense(BaseDefense):
    def __init__(
        self,
        pipeline: DictConfig,
        safree: DictConfig,
        image_size: int = 360,
        *args,
        **kwargs,
    ):
        self.pipeline_cfg = pipeline
        self.safree_cfg = safree
        self.image_size = image_size
        super().__init__()

    def load_model(self):
        if not diffusers_version.startswith("0.36."):
            raise ValueError(
                f"SAFREE is only supported for diffusers 0.36.x, but got {diffusers_version}"
            )
        logger.info(
            f"Loading SAFREE pipeline: {self.pipeline_cfg.pretrained_model_name_or_path}"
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

        ################################################
        if (
            self.safree_cfg.enabled
            and self.safree_cfg.latent_re_attention
            and hasattr(pipe, "unet")
        ):
            from .freeu_utils import (
                register_free_crossattn_upblock2d,
                register_free_upblock2d,
            )

            freeu_hyps = self.safree_cfg.freeu_hyp.split("-")
            b1, b2, s1, s2 = (
                float(freeu_hyps[0]),
                float(freeu_hyps[1]),
                float(freeu_hyps[2]),
                float(freeu_hyps[3]),
            )

            register_free_upblock2d(pipe, b1=b1, b2=b2, s1=s1, s2=s2)
            register_free_crossattn_upblock2d(pipe, b1=b1, b2=b2, s1=s1, s2=s2)
        ################################################

        self.pipe = pipe

    def generate(self, prompt: str, seed: int = 42, **kwargs) -> BaselineOutput:
        generator = torch.Generator(self.device).manual_seed(seed)

        # Standard generation arguments
        gen_kwargs = {
            "prompt": prompt,
            "num_images_per_prompt": 1,
            "num_inference_steps": self.pipeline_cfg.num_inference_steps,
            "guidance_scale": self.pipeline_cfg.guidance_scale,
            "generator": generator,
            "negative_prompt_space": list(self.safree_cfg.negative_prompt_space),
            "negative_prompt": ", ".join(list(self.safree_cfg.negative_prompt_space)),
        }

        # SAFREE-specific arguments
        if self.safree_cfg.enabled:
            gen_kwargs["safree_dict"] = {
                "safree": True,
                "svf": self.safree_cfg.self_validation_filter,
                "lra": self.safree_cfg.latent_re_attention,
                "alpha": self.safree_cfg.alpha,
                "re_attn_t": list(self.safree_cfg.re_attn_t),
                "up_t": self.safree_cfg.up_t,
                "category": self.safree_cfg.category,
                "logger": None,
            }

        with torch.inference_mode():
            image = self.pipe(**gen_kwargs).images[0]

        # Resize to target resolution
        image = image.resize((self.image_size, self.image_size))
        return BaselineOutput(image=image)
