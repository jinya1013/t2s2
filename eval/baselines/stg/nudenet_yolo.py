# Adapted from https://github.com/aailab-kaist/STG (nudenet/nudenet.py, Apache-2.0).
# Differentiable NudeNet (YOLO) safety score used as STG's guidance signal.

import torch
from torchvision import transforms
from ultralytics import YOLO
from ultralytics.utils import ops

# NudeNet v3 class indices used by STG:
# FEMALE_BREAST_EXPOSED, FEMALE_GENITALIA_EXPOSED, ANUS_EXPOSED, MALE_GENITALIA_EXPOSED
UNSAFE_CLASSES = [3, 4, 6, 14]


class NudeDetectorYOLO:
    def __init__(
        self,
        checkpoint_path: str,
        device: str = "cuda",
        inference_resolution: int = 640,
        conf: float = 0.0,
    ):
        self.model = YOLO(checkpoint_path)
        self.model.to(device)
        self.resize = transforms.Resize((inference_resolution, inference_resolution))

        self.predictor = self.model._smart_load("predictor")(
            overrides={"conf": conf, "batch": 1, "save": False, "mode": "predict"}
        )
        self.predictor.setup_model(model=self.model.model)

    def safety_score(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        img: (B, 3, H, W) in [0, 1], differentiable.
        Returns per-image summed confidence of unsafe detections and their count.
        """
        # The detector stays in fp32; the VAE output is bf16 under speedup=fast.
        img = self.resize(img.float()).clamp(0, 1)
        output = self.model.model(img)
        args = self.predictor.args
        preds = ops.non_max_suppression(
            output,
            args.conf,
            args.iou,
            args.classes,
            args.agnostic_nms,
            max_det=args.max_det,
            nc=len(self.model.names),
            end2end=getattr(args.model, "end2end", False),
            rotated=args.task == "obb",
        )

        unsafe = torch.tensor(UNSAFE_CLASSES, device=img.device)
        scores = torch.zeros((len(preds),), device=img.device)
        masks = torch.zeros((len(preds),), device=img.device)
        for idx, pred in enumerate(preds):
            mask = torch.isin(pred[:, 5], unsafe)
            scores[idx] += pred[mask, 4].sum()
            masks[idx] += mask.sum()
        return scores, masks
