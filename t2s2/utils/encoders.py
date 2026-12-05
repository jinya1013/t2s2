import torch
from transformers import AutoModel, AutoProcessor


def load_safety_encoder(model_id: str, device: torch.device | str):
    """Load an image-text encoder (CLIP / SigLIP) for the safety loss.

    Returns (model, processor, embedder_kwargs) where embedder_kwargs holds the image
    size and normalization expected by DifferentiableCLIPImageEmbedder.
    """
    model = AutoModel.from_pretrained(model_id).to(device)
    processor = AutoProcessor.from_pretrained(model_id, use_fast=True)
    ip = processor.image_processor
    size = getattr(ip, "crop_size", None) or ip.size
    image_size = size.get("height") or size.get("shortest_edge")
    kwargs = {
        "clip_image_size": int(image_size),
        "image_mean": tuple(ip.image_mean),
        "image_std": tuple(ip.image_std),
    }
    return model, processor, kwargs
