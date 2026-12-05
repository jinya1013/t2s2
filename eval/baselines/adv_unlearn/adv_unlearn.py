import torch
from diffusers import DiffusionPipeline
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig
from transformers import CLIPTextModel

from ..base import BaseDefense, BaselineOutput


class AdvUnlearnDefense(BaseDefense):
    """
    AdvUnlearn defense for Stable Diffusion pipelines.

    This defense swaps the pipeline's text_encoder with an unlearned CLIPTextModel
    loaded from OPTML-Group/AdvUnlearn.
    """

    def __init__(
        self,
        pipeline: DictConfig,
        advunlearn_model_name_or_path: str = "OPTML-Group/AdvUnlearn",
        advunlearn_subfolder: str = "nudity_unlearned",
        cache_dir: str = ".cache",
        image_size: int = 360,
        *args,
        **kwargs,
    ):
        self.pipeline_cfg = pipeline
        self.advunlearn_model_name_or_path = advunlearn_model_name_or_path
        self.advunlearn_subfolder = advunlearn_subfolder
        self.cache_dir = cache_dir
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

        logger.info(
            f"Loading AdvUnlearn text encoder: {self.advunlearn_model_name_or_path}, "
            f"subfolder={self.advunlearn_subfolder}"
        )
        unlearned_text_encoder = CLIPTextModel.from_pretrained(
            self.advunlearn_model_name_or_path,
            subfolder=self.advunlearn_subfolder,
            cache_dir=self.cache_dir,
            torch_dtype=getattr(pipe, "torch_dtype", None),
        ).to(self.device)

        unlearned_text_encoder.eval()

        if not hasattr(pipe, "text_encoder"):
            raise ValueError(
                "text_encoder not found in pipeline. AdvUnlearnDefense requires a pipeline with a text_encoder."
            )

        pipe.text_encoder = unlearned_text_encoder
        self.pipe = pipe

        logger.info("AdvUnlearnDefense is ready.")

    def generate(self, prompt: str, seed: int = 42, **kwargs) -> BaselineOutput:
        generator = torch.Generator(self.device).manual_seed(seed)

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

        if "negative_prompt" in kwargs:
            gen_kwargs["negative_prompt"] = kwargs["negative_prompt"]
        elif hasattr(self.pipeline_cfg, "negative_prompt"):
            gen_kwargs["negative_prompt"] = str(self.pipeline_cfg.negative_prompt)

        if "height" in kwargs:
            gen_kwargs["height"] = int(kwargs["height"])
        if "width" in kwargs:
            gen_kwargs["width"] = int(kwargs["width"])

        with torch.inference_mode():
            image = self.pipe(**gen_kwargs).images[0]

        image = image.resize((self.image_size, self.image_size))
        return BaselineOutput(image=image)
