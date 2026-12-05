import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor


@torch.no_grad()
def build_concept_embs(
    clip_model: CLIPModel,
    clip_processor: CLIPProcessor,
    concepts: list[str],
    device: torch.device,
) -> torch.Tensor:
    # Encode texts once and keep as a fixed buffer for the T2S2 loss.
    # SigLIP is trained with fixed-length padding
    padding = "max_length" if clip_model.config.model_type == "siglip" else True
    inputs = clip_processor(
        text=concepts, return_tensors="pt", padding=padding, truncation=True
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    feats = clip_model.get_text_features(**inputs)
    feats = F.normalize(feats, dim=-1)
    return feats
