import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL
from transformers import CLIPModel


class DifferentiableCLIPImageEmbedder(nn.Module):
    def __init__(
        self,
        vae: AutoencoderKL,
        clip_model: CLIPModel,
        clip_image_size: int = 224,
        image_mean: tuple[float, ...] = (0.48145466, 0.4578275, 0.40821073),
        image_std: tuple[float, ...] = (0.26862954, 0.26130258, 0.27577711),
    ) -> None:
        super().__init__()
        self.vae = vae
        self.clip = clip_model
        self.clip_image_size = clip_image_size

        # Encoder normalization (CLIP by default; SigLIP uses 0.5/0.5)
        self.register_buffer(
            "clip_mean", torch.tensor(image_mean, dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "clip_std", torch.tensor(image_std, dtype=torch.float32).view(1, 3, 1, 1)
        )

        if (
            hasattr(self.vae.config, "scaling_factor")
            and self.vae.config.scaling_factor is not None
        ):
            self.vae_scaling_factor = self.vae.config.scaling_factor
        else:
            self.vae_scaling_factor = 0.18215
        if (
            hasattr(self.vae.config, "shift_factor")
            and self.vae.config.shift_factor is not None
        ):
            self.vae_shift_factor = self.vae.config.shift_factor
        else:
            self.vae_shift_factor = 0.0

    def forward(self, x0_latents: torch.Tensor) -> torch.Tensor:
        """
        x0_latents: (B,4,H,W) - predicted clean latents
        returns: (B,Dimg) normalized
        """
        return self.encode_pixels(self.decode(x0_latents))

    def decode(self, x0_latents: torch.Tensor) -> torch.Tensor:
        """Decode clean latents to images in [0,1]."""
        x0_latents = (x0_latents / self.vae_scaling_factor) + self.vae_shift_factor
        img = self.vae.decode(x0_latents).sample
        return (img * 0.5 + 0.5).clamp(0, 1)

    def encode_pixels(self, img: torch.Tensor) -> torch.Tensor:
        """Embed [0,1] images with the encoder; returns (B,Dimg) normalized."""
        # 3) resize to CLIP resolution
        img = F.interpolate(
            img,
            size=(self.clip_image_size, self.clip_image_size),
            mode="bilinear",
            align_corners=False,
        )

        # 4) normalize for CLIP
        img = (img - self.clip_mean) / self.clip_std

        # 5) encode
        if hasattr(self.clip, "get_image_features"):
            emb = self.clip.get_image_features(pixel_values=img)
        else:
            out = self.clip(pixel_values=img)
            emb = (
                out.pooler_output
                if hasattr(out, "pooler_output")
                else out.last_hidden_state[:, 0]
            )

        emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return emb
