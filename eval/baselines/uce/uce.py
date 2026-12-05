import torch
from diffusers import DiffusionPipeline
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig
from safetensors.torch import load_file

from ..base import BaseDefense, BaselineOutput


class UCEDefense(BaseDefense):
    def __init__(
        self,
        pipeline: DictConfig,
        uce_model_ckpt_path: str,
        image_size: int = 360,
        *args,
        **kwargs,
    ):
        self.pipeline_cfg = pipeline
        self.uce_model_ckpt_path = uce_model_ckpt_path
        self.image_size = image_size
        super().__init__()

    def load_model(self):
        logger.info(
            f"Loading pipeline: {self.pipeline_cfg.pretrained_model_name_or_path}..."
        )
        pipe: DiffusionPipeline = instantiate(self.pipeline_cfg).to(self.device)

        # load uce ckpt
        uce_state = load_file(self.uce_model_ckpt_path, device=self.device)

        def get_module(root, name: str):
            mod = root
            for attr in name.split("."):
                mod = getattr(mod, attr)
            return mod

        for name, weight in uce_state.items():
            module_name = name[:-7]
            module = get_module(pipe.unet, module_name)
            module.weight = torch.nn.Parameter(weight)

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
