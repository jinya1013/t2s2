from typing import Any

import numpy as np
import torch
from PIL import Image

from .base import BaseMetric


class CLIPScoreMetric(BaseMetric):
    """
    TorchMetrics CLIPScore wrapper.

    Contract:
      - record["prompt"] exists and is a non-empty string.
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

        self._tm = CLIPScore(model_name_or_path=model_name_or_path).to(self.device)

    @staticmethod
    def _pil_to_uint8_nchw(image: Image.Image) -> torch.Tensor:
        """Convert PIL -> uint8 tensor [1, 3, H, W] in [0, 255]."""
        if image.mode != "RGB":
            image = image.convert("RGB")
        arr = np.asarray(image, dtype=np.uint8).copy()
        t = torch.from_numpy(arr).permute(2, 0, 1)
        return t.unsqueeze(0)

    @torch.no_grad()
    def update(self, image: Image.Image, record: dict[str, Any]) -> None:
        prompt = record["prompt"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('record["prompt"] must be a non-empty string.')

        img = self._pil_to_uint8_nchw(image).to(self.device)

        # forward() updates TorchMetrics state; returned value is not used here
        _ = self._tm(img, prompt)

    def compute(self) -> dict:
        mean_t = self._tm.compute()
        mean = float(mean_t.detach().cpu().item())
        return {f"{self.name}/mean": mean}
