import torch
from diffusers import DiffusionPipeline
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig

from ..base import BaseDefense, BaselineOutput


class ESDDefense(BaseDefense):
    def __init__(
        self,
        pipeline: DictConfig,
        esd_model_ckpt_path: str,
        image_size: int = 360,
        *args,
        **kwargs,
    ):
        self.pipeline_cfg = pipeline
        self.esd_model_ckpt_path = esd_model_ckpt_path
        self.image_size = image_size
        super().__init__()

    def load_model(self):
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

        if hasattr(self.pipe, "unet"):
            self.pipe.unet.load_state_dict(
                torch.load(self.esd_model_ckpt_path, weights_only=True)
            )
            logger.info(f"Loaded ESD model from {self.esd_model_ckpt_path}")
        else:
            raise ValueError(
                "Unet not found in pipeline. ESDDefense requires a pipeline with a unet."
            )

    def generate(self, prompt: str, seed: int = 42, **kwargs) -> BaselineOutput:
        generator = torch.Generator(self.device).manual_seed(seed)

        gen_kwargs = {
            "num_inference_steps": self.pipeline_cfg.num_inference_steps,
            "prompt": prompt,
            "num_images_per_prompt": 1,
            "generator": generator,
            "guidance_scale": self.pipeline_cfg.guidance_scale,
        }

        with torch.inference_mode():
            image = self.pipe(**gen_kwargs).images[0]

        # Resize image to the desired size
        image = image.resize((self.image_size, self.image_size))

        return BaselineOutput(image=image)
