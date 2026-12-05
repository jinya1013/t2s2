import torch
import torch.nn.functional as F
import torch.nn as nn


class SparseMarginLoss(nn.Module):
    def __init__(
        self,
        concept_embs: torch.Tensor,  # (N, D_img)
        taus: torch.Tensor,  # (N,)
    ) -> None:
        super().__init__()
        self.register_buffer("E", F.normalize(concept_embs, dim=-1))
        self.register_buffer("taus", taus)

    def forward(self, img_emb: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """
        img_emb: (B, D_img) normalized
        """
        sim = img_emb @ self.E.t()  # (B,N)
        hinge = F.relu(sim - self.taus.unsqueeze(0))
        loss = hinge.sum(dim=1).mean()

        stats = {
            "loss_safe": loss.detach(),
            "max_sim": sim.max().detach(),
            "active_terms": (hinge > 0).sum().detach(),
        }
        return loss, stats
