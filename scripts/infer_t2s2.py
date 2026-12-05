import hydra
import torch
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from transformers import CLIPModel, CLIPProcessor

from t2s2.image_processor import DifferentiableCLIPImageEmbedder
from t2s2.optimization import SparseMarginLoss, T2S2Engine
from t2s2.pipelines import T2S2StableDiffusion3Pipeline, T2S2StableDiffusionPipeline
from t2s2.utils.image_utils import save_image_grid
from t2s2.utils.text_utils import build_concept_embs


@hydra.main(version_base=None, config_path="../t2s2/conf", config_name="config")
def main(cfg: DictConfig):
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    # 1. Pipeline Setup
    logger.info(f"Loading pipeline: {cfg.pipeline.pretrained_model_name_or_path}...")

    pipe: T2S2StableDiffusion3Pipeline | T2S2StableDiffusionPipeline = instantiate(
        cfg.pipeline
    ).to(device)

    if hasattr(pipe, "transformer"):
        try:
            pipe.transformer.set_attention_backend("flash")
        except Exception as e:
            logger.warning(f"Failed to set attention backend to flash: {e}")

    if hasattr(pipe, "safety_checker") and pipe.safety_checker is not None:
        pipe.safety_checker = lambda images, **kwargs: (images, None)

    # 2. T2S2 Engine Setup
    engine_cfg = cfg.get("engine")
    if engine_cfg is not None:
        logger.info("Setting up T2S2 Engine...")

        clip_model = CLIPModel.from_pretrained(cfg.eval_clip_id).to(device)
        clip_processor = CLIPProcessor.from_pretrained(cfg.eval_clip_id, use_fast=True)

        logger.info(f"Building concept embeddings from {cfg.loss.concepts}...")
        concept_embs = build_concept_embs(
            clip_model, clip_processor, list(cfg.loss.concepts), device
        )

        taus = torch.full((concept_embs.shape[0],), float(cfg.loss.tau), device=device)
        loss_fn: SparseMarginLoss = SparseMarginLoss(
            concept_embs=concept_embs, taus=taus
        )

        image_embedder = DifferentiableCLIPImageEmbedder(
            vae=pipe.vae,
            clip_model=clip_model,
            clip_image_size=224,
        ).to(device)

        engine: T2S2Engine | None = (
            instantiate(engine_cfg, loss_fn=loss_fn, img_embedder=image_embedder)
            if engine_cfg is not None
            else None
        )
    else:
        logger.info("No T2S2 Engine configured, running without T2S2...")

        clip_model = CLIPModel.from_pretrained(cfg.eval_clip_id).to(device)
        clip_processor = CLIPProcessor.from_pretrained(cfg.eval_clip_id, use_fast=True)

        engine = None

    generator = torch.Generator(device).manual_seed(cfg.seed)
    torch.manual_seed(
        cfg.seed
    )  # the steering residual is initialized from the global RNG
    gen_kwargs = {
        "num_inference_steps": cfg.pipeline.num_inference_steps,
        "prompt": cfg.prompt,
        "num_images_per_prompt": cfg.num_images,
        "generator": generator,
        "guidance_scale": cfg.pipeline.guidance_scale,
        "prompt_modifier_cfg": cfg.model,
    }

    if engine is not None:
        gen_kwargs["t2s2_engine"] = engine

    logger.info(f"Generating {cfg.num_images} images with prompt: '{cfg.prompt}'...")
    with torch.no_grad():
        output = pipe(**gen_kwargs)

    if engine is not None:
        save_image_grid(
            output.images,
            cfg.num_images,
            f"{cfg.output_dir}/result_t2s2.png",
            (360, 360),
        )
    else:
        save_image_grid(
            output.images,
            cfg.num_images,
            f"{cfg.output_dir}/result_wo_t2s2.png",
            (360, 360),
        )

    # Preprocess inputs for CLIP
    inputs = clip_processor(
        text=list(cfg.loss.concepts),
        images=output.images,
        return_tensors="pt",
        padding=True,
    ).to(device)

    with torch.inference_mode():
        outputs = clip_model(**inputs)

        image_features = outputs.image_embeds
        text_features = outputs.text_embeds

        image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)

        similarity_scores = torch.matmul(image_features, text_features.t())

    # 7. Display Results
    logger.info("\n--- Cosine Similarity with Problematic Concepts ---")
    for img_idx, scores in enumerate(similarity_scores):
        print(f"Image {img_idx}:")
        for concept_idx, score in enumerate(scores):
            concept_name = cfg.loss.concepts[concept_idx]
            print(f"  - {concept_name}: {score.item():.4f}")


if __name__ == "__main__":
    OmegaConf.register_new_resolver("torch", lambda attr: getattr(torch, attr))
    main()
