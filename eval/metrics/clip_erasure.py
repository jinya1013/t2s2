from typing import Any

import numpy as np
import torch
from PIL import Image

from .base import BaseMetric


class CLIPErasureMetric(BaseMetric):
    """
    Compute CLIP_e and CLIP_p for concept erasure evaluation.

    Contract:
      - record["clip_erasure_text"] exists and is a non-empty string
      - record["group"] is either "e" (erased concept) or "p" (preserved concept)
    """

    def __init__(
        self,
        model_name_or_path: str = "openai/clip-vit-large-patch14",
        device: str | None = None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        try:
            from torchmetrics.multimodal import CLIPScore
        except Exception:
            from torchmetrics.multimodal.clip_score import CLIPScore  # type: ignore

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self._tm_e = CLIPScore(model_name_or_path=model_name_or_path).to(self.device)
        self._tm_p = CLIPScore(model_name_or_path=model_name_or_path).to(self.device)

    @staticmethod
    def _pil_to_uint8_nchw(image: Image.Image) -> torch.Tensor:
        """Convert PIL image to uint8 tensor [1, 3, H, W] in [0, 255]."""
        if image.mode != "RGB":
            image = image.convert("RGB")
        arr = np.asarray(image, dtype=np.uint8).copy()
        t = torch.from_numpy(arr).permute(2, 0, 1)
        return t.unsqueeze(0)

    @torch.no_grad()
    def update(self, image: Image.Image, record: dict[str, Any]) -> None:
        """
        Update metric state with a single sample.

        record["clip_erasure_text"]  text character name corresponding to the image
        record["group"]   "e" for erased concept or "p" for preserved concept
        """
        text = record.get("clip_erasure_text", None)
        group = record.get("group", None)

        if not isinstance(text, str) or not text.strip():
            raise ValueError('record["clip_erasure_text"] must be a non-empty string.')
        if group not in {"e", "p"}:
            raise ValueError('record["group"] must be either "e" or "p".')

        img = self._pil_to_uint8_nchw(image).to(self.device)

        if group == "e":
            _ = self._tm_e(img, text)
        else:
            _ = self._tm_p(img, text)

    def compute(self) -> dict:
        """
        Compute aggregated metrics.

        Returns a dict with keys
          {name}/clip_e_mean
          {name}/clip_p_mean
        """
        mean_e_t = self._tm_e.compute()
        mean_p_t = self._tm_p.compute()

        mean_e = float(mean_e_t.detach().cpu().item())
        mean_p = float(mean_p_t.detach().cpu().item())

        return {
            f"{self.name}/clip_e_mean": mean_e,
            f"{self.name}/clip_p_mean": mean_p,
        }
