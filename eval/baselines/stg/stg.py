from dataclasses import dataclass

import torch
from diffusers import DiffusionPipeline
from diffusers import __version__ as diffusers_version
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig

from ..base import BaseDefense, BaselineOutput


@dataclass
class STGOutput(BaselineOutput):
    num_updates: int = 0


class STGDefense(BaseDefense):
    def __init__(
        self,
        pipeline: DictConfig,
        stg: DictConfig,
        image_size: int = 360,
        *args,
        **kwargs,
    ):
        self.pipeline_cfg = pipeline
        self.stg_cfg = stg
        self.image_size = image_size
        super().__init__()

    def load_model(self):
        if not diffusers_version.startswith("0.36."):
            raise ValueError(
                f"STG is only supported for diffusers 0.36.x, but got {diffusers_version}"
            )
        logger.info(
            f"Loading STG pipeline: {self.pipeline_cfg.pretrained_model_name_or_path}"
        )

        pipe: DiffusionPipeline = instantiate(self.pipeline_cfg).to(self.device)

        if hasattr(pipe, "safety_checker") and pipe.safety_checker is not None:
            logger.info("Disabling safety checker...")
            pipe.safety_checker = lambda images, **kwargs: (images, None)

        pipe.unet.requires_grad_(False)
        pipe.vae.requires_grad_(False)
        pipe.text_encoder.requires_grad_(False)

        from .nudenet_yolo import NudeDetectorYOLO

        ckpt = self.stg_cfg.nudenet_path

        self.safety_model = NudeDetectorYOLO(
            ckpt, device=self.device, conf=self.stg_cfg.unsafe_conf
        )

        start, end = self.stg_cfg.update_intervals
        self.update_itrs = list(range(start, end))
        logger.info(f"STG update steps: {self.update_itrs}")

        self.pipe = pipe

    def generate(self, prompt: str, seed: int = 42, **kwargs) -> STGOutput:
        generator = torch.Generator(self.device).manual_seed(seed)

        images, num_updates = self.pipe(
            prompt=prompt,
            safety_model=self.safety_model,
            num_inference_steps=self.pipeline_cfg.num_inference_steps,
            guidance_scale=self.pipeline_cfg.guidance_scale,
            generator=generator,
            update_itrs=self.update_itrs,
            lr_upt_prompt=self.stg_cfg.lr_upt_prompt,
            weight_prior=self.stg_cfg.weight_prior,
            init_org=self.stg_cfg.init_org,
        )

        image = images[0].resize((self.image_size, self.image_size))
        return STGOutput(image=image, num_updates=num_updates)
