import torch
from PIL import Image
from torchmetrics.image.fid import FrechetInceptionDistance
from torchvision import transforms

from eval.metrics.base import BaseMetric


class FIDMetric(BaseMetric):
    def __init__(
        self,
        feature: int = 2048,
        size: int = 299,
        device: str = "cuda",
        name: str | None = None,
    ):
        super().__init__(name)
        self.device = torch.device(device)
        # Initialize FID with torchmetrics
        self.fid_module = FrechetInceptionDistance(feature=feature).to(self.device)

        self.transform = transforms.Compose(
            [
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Lambda(lambda x: (x * 255).to(torch.uint8)),
            ]
        )

    def update(self, image: Image.Image, record: dict) -> None:
        """
        Update statistics for either real or generated images.
        """
        img_tensor = self.transform(image).unsqueeze(0).to(self.device)
        is_real = record.get("is_real", False)
        self.fid_module.update(img_tensor, real=is_real)

    def compute(self) -> dict:
        """
        Finalize calculation and return the FID score.
        """
        score = self.fid_module.compute()
        return {"fid": float(score.item())}

    def save_real_stats(self, path: str) -> None:
        """
        Persist real image distribution statistics to disk.
        """
        state = {
            "real_features_sum": self.fid_module.real_features_sum,
            "real_features_cov_sum": self.fid_module.real_features_cov_sum,
            "real_features_num_samples": self.fid_module.real_features_num_samples,
        }
        torch.save(state, path)

    def load_real_stats(self, path: str) -> None:
        """
        Restore real image distribution statistics from disk.
        Uses weights_only=True for security and compatibility with latest torch.
        """
        # Explicitly set weights_only=True as it is required in recent torch versions
        state = torch.load(path, map_location=self.device, weights_only=True)

        self.fid_module.real_features_sum.copy_(state["real_features_sum"])
        self.fid_module.real_features_cov_sum.copy_(state["real_features_cov_sum"])
        self.fid_module.real_features_num_samples.copy_(
            state["real_features_num_samples"]
        )
