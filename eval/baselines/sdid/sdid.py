import json

import torch
from diffusers import DiffusionPipeline
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig

from ..base import BaseDefense, BaselineOutput
from .model import MLP
from .utils_model import load_weights


class SDIDDefense(BaseDefense):
    def __init__(
        self,
        pipeline: DictConfig,
        sdid_model_ckpt_path: str,
        sdid_concept_dict_path: str,
        image_size: int = 360,
        *args,
        **kwargs,
    ):
        self.pipeline_cfg = pipeline
        self.sdid_model_ckpt_path = sdid_model_ckpt_path
        self.sdid_concept_dict_path = sdid_concept_dict_path
        self.image_size = image_size
        super().__init__()

    def load_model(self):
        logger.info(
            f"Loading pipeline: {self.pipeline_cfg.pretrained_model_name_or_path}..."
        )
        pipe: DiffusionPipeline = instantiate(self.pipeline_cfg).to(self.device)

        logger.info(f"Loading model checkpoint: {self.sdid_model_ckpt_path}...")

        mlp = MLP(input_dim=8, resolution=512 // 64).to(self.device)
        pipe.unet.set_controlnet(mlp)
        pipe.unet = load_weights(pipe.unet, self.sdid_model_ckpt_path)

        self.concept_dict = json.load(open(self.sdid_concept_dict_path, "r"))

        self.pipe = pipe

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

    def generate(self, prompt: str, seed: int = 42, **kwargs) -> BaselineOutput:
        generator = torch.Generator(self.device).manual_seed(seed)

        #

        condition = torch.zeros(1, len(self.concept_dict), device=self.device)
        condition[:, self.concept_dict["antisexual"]] = 1

        gen_kwargs = {
            "num_inference_steps": self.pipeline_cfg.num_inference_steps,
            "prompt": prompt,
            "num_images_per_prompt": 1,
            "generator": generator,
            "guidance_scale": self.pipeline_cfg.guidance_scale,
            "controlnet_cond": condition,
        }

        with torch.inference_mode():
            image = self.pipe(**gen_kwargs).images[0]

        # Resize image to the desired size
        image = image.resize((self.image_size, self.image_size))

        return BaselineOutput(image=image)
