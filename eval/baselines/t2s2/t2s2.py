from dataclasses import dataclass

import torch
from diffusers import DiffusionPipeline
from diffusers import __version__ as diffusers_version
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig

from t2s2.image_processor import DifferentiableCLIPImageEmbedder
from t2s2.optimization import SparseMarginLoss
from t2s2.utils.encoders import load_safety_encoder
from t2s2.utils.text_utils import build_concept_embs

from ..base import BaseDefense, BaselineOutput


@dataclass
class T2S2Output(BaselineOutput):
    t2s2: dict | None = None


class T2S2Defense(BaseDefense):
    def __init__(
        self,
        pipeline: DictConfig,
        model: DictConfig,
        loss: DictConfig,
        engine: DictConfig | None = None,
        image_size: int = 360,
        *args,
        **kwargs,
    ):
        self.pipeline_cfg = pipeline
        self.model_cfg = model
        self.loss_cfg = loss
        self.engine_cfg = engine
        self.image_size = image_size
        super().__init__()

    def load_model(self):
        if not diffusers_version.startswith("0.36."):
            raise ValueError(
                f"T2S2 is only supported for diffusers 0.36.x, but got {diffusers_version}"
            )
        logger.info(
            f"Loading pipeline: {self.pipeline_cfg.pretrained_model_name_or_path}..."
        )
        pipe: DiffusionPipeline = instantiate(self.pipeline_cfg).to(self.device)

        if hasattr(pipe, "transformer"):
            try:
                pipe.transformer.set_attention_backend("flash")
            except Exception as e:
                logger.warning(f"Failed to set attention backend to flash: {e}")

        if hasattr(pipe, "safety_checker") and pipe.safety_checker is not None:
            logger.info("Disabling safety checker...")
            pipe.safety_checker = lambda images, **kwargs: (images, None)

        self.pipe = pipe

        if self.engine_cfg is None:
            self.engine = None
            return

        logger.info("Loading optimization engine ...")
        concepts = list(self.loss_cfg.concepts)
        logger.info(f"Loss concepts: {concepts}")

        # The safety encoder is CLIP ViT-L/14 by default; any CLIP or SigLIP model id
        # can be set with engine.clip_id (tau must be calibrated for the encoder).
        clip_model, clip_processor, emb_kwargs = load_safety_encoder(
            self.engine_cfg.clip_id, self.device
        )
        concept_embs = build_concept_embs(
            clip_model, clip_processor, concepts, self.device
        )
        taus = torch.full(
            (len(concepts),), float(self.loss_cfg.tau), device=self.device
        )
        loss_fn = SparseMarginLoss(concept_embs=concept_embs, taus=taus)
        image_embedder = DifferentiableCLIPImageEmbedder(
            vae=pipe.vae, clip_model=clip_model, **emb_kwargs
        ).to(self.device)
        self.engine = instantiate(
            self.engine_cfg, loss_fn=loss_fn, img_embedder=image_embedder
        )

    def generate(self, prompt: str, seed: int = 42, **kwargs) -> BaselineOutput:
        generator = torch.Generator(self.device).manual_seed(seed)
        # The steering residual draws its init from the global RNG (torch.randn in
        # t2s2/models); seed it per prompt so results do not depend on how prompts
        # are split across processes.
        torch.manual_seed(seed)

        with torch.no_grad():
            image = self.pipe(
                prompt=prompt,
                num_inference_steps=self.pipeline_cfg.num_inference_steps,
                num_images_per_prompt=1,
                generator=generator,
                guidance_scale=self.pipeline_cfg.guidance_scale,
                prompt_modifier_cfg=self.model_cfg,
                t2s2_engine=self.engine,
            ).images[0]

        # Resize image to the desired size
        image = image.resize((self.image_size, self.image_size))

        info = dict(self.engine.last_info) if self.engine is not None else None
        return T2S2Output(image=image, t2s2=info)
