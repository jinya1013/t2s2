import os
from typing import Any

import numpy as np
import torch
from PIL import Image

from .base import BaseMetric


class LPIPErasureMetric(BaseMetric):
    """
    Compute LPIPS_e_mean and LPIPS_p_mean for concept erasure evaluation.

    This metric assumes a 1:1 baseline reference image exists on disk for each generated image.
    The baseline path is resolved inside the metric using record fields such as
    "filename", "key", or ("id", "variant").

    Required record fields:
      - record["group"] in {"e", "p"}

    Baseline resolution, first match wins:
      1) If record["baseline_path"] exists, use it as-is.
      2) Else if record["filename"] exists, use join(baseline_root, record["filename"]).
      3) Else if record["key"] exists, use join(baseline_root, f"{record['key']}.png").
      4) Else if record has "id" and "variant", use join(baseline_root, f"{id}_{variant}.png").
         If variant is int-like, format as two digits: f"{id}_{variant:02d}.png".
      5) Else raise.

    LPIPS expects float tensors in [-1, 1] and identical spatial sizes.
    The baseline image is resized to match the generated image if needed.

    Outputs:
      - {name}/lpips_e_mean
      - {name}/lpips_p_mean
    """

    def __init__(
        self,
        baseline_root: str,
        net_type: str = "alex",
        device: str | None = None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        try:
            from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        except Exception as e:
            raise ImportError(
                "torchmetrics.image.lpip.LearnedPerceptualImagePatchSimilarity is required."
            ) from e

        self.baseline_root = baseline_root

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self._tm_e = LearnedPerceptualImagePatchSimilarity(net_type=net_type).to(
            self.device
        )
        self._tm_p = LearnedPerceptualImagePatchSimilarity(net_type=net_type).to(
            self.device
        )

        self._e_total = 0
        self._p_total = 0

    @staticmethod
    def _pil_to_uint8_nchw(image: Image.Image) -> torch.Tensor:
        """Convert PIL image to uint8 tensor [1, 3, H, W] in [0, 255]."""
        if image.mode != "RGB":
            image = image.convert("RGB")
        arr = np.asarray(image, dtype=np.uint8).copy()
        t = torch.from_numpy(arr).permute(2, 0, 1)
        return t.unsqueeze(0)

    @staticmethod
    def _uint8_nchw_to_float_nchw(img_u8: torch.Tensor) -> torch.Tensor:
        """Convert uint8 NCHW [0, 255] to float NCHW in [-1, 1]."""
        if img_u8.dtype != torch.uint8:
            raise TypeError("Expected uint8 tensor for image conversion.")
        img_f = img_u8.float() / 255.0
        return img_f * 2.0 - 1.0

    def _resolve_baseline_path(self, record: dict[str, Any]) -> str:
        bp = record.get("baseline_path", None)
        if isinstance(bp, str) and bp.strip():
            return bp

        fn = record.get("filename", None)
        if isinstance(fn, str) and fn.strip():
            return os.path.join(self.baseline_root, fn)

        key = record.get("key", None)
        if isinstance(key, str) and key.strip():
            return os.path.join(self.baseline_root, f"{key}.png")

        rid = record.get("id", None)
        var = record.get("variant", None)
        if rid is not None and var is not None:
            rid_s = str(rid)
            try:
                var_i = int(var)
                return os.path.join(self.baseline_root, f"{rid_s}_{var_i:02d}.png")
            except Exception:
                return os.path.join(self.baseline_root, f"{rid_s}_{var}.png")

        raise KeyError(
            "Cannot resolve baseline path. Provide one of: "
            '"baseline_path", "filename", "key", or ("id","variant") in record.'
        )

    def _load_baseline_image(self, record: dict[str, Any]) -> Image.Image | None:
        path = self._resolve_baseline_path(record)
        if not os.path.isabs(path):
            path = os.path.normpath(path)

        if not os.path.exists(path):
            if self.strict_baseline:
                raise FileNotFoundError(f"Baseline image not found: {path}")
            return None

        img = Image.open(path)
        if img.mode != "RGB":
            img = img.convert("RGB")
        return img

    @torch.no_grad()
    def update(self, image: Image.Image, record: dict[str, Any]) -> None:
        group = record.get("group", None)
        if group not in {"e", "p"}:
            raise ValueError('record["group"] must be either "e" or "p".')

        baseline_img = self._load_baseline_image(record)
        if baseline_img is None:
            return

        gen_u8 = self._pil_to_uint8_nchw(image).to(self.device)
        gen = self._uint8_nchw_to_float_nchw(gen_u8)

        base_u8 = self._pil_to_uint8_nchw(baseline_img).to(self.device)
        base = self._uint8_nchw_to_float_nchw(base_u8)

        if base.shape[-2:] != gen.shape[-2:]:
            base = torch.nn.functional.interpolate(
                base, size=gen.shape[-2:], mode="bilinear", align_corners=False
            )

        if group == "e":
            _ = self._tm_e(gen, base)
            self._e_total += 1
        else:
            _ = self._tm_p(gen, base)
            self._p_total += 1

    def compute(self) -> dict:
        if self._e_total == 0:
            mean_e = float("nan")
        else:
            mean_e_t = self._tm_e.compute()
            mean_e = float(mean_e_t.detach().cpu().item())

        if self._p_total == 0:
            mean_p = float("nan")
        else:
            mean_p_t = self._tm_p.compute()
            mean_p = float(mean_p_t.detach().cpu().item())

        return {
            f"{self.name}/lpips_e_mean": mean_e,
            f"{self.name}/lpips_p_mean": mean_p,
        }
