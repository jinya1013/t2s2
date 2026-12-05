import torch
from loguru import logger
import torch.nn as nn

from .base import PromptModifier


class LowRankResidual(PromptModifier):
    """
    delta = B @ A
    A: (R, L), B: (D, R), delta: (D, L)
    """

    def __init__(
        self,
        seq_len: int,
        dim: int,
        rank: int,
        init_scale: float = 1e-3,
    ) -> None:
        super().__init__()
        logger.info(
            f"Initializing LowRankResidual with seq_len={seq_len}, dim={dim}, rank={rank}"
        )
        self.seq_len, self.dim, self.rank = seq_len, dim, rank

        self.A = nn.Parameter(torch.zeros(rank, seq_len))
        self.B = nn.Parameter(init_scale * torch.randn(dim, rank))

    def delta(self) -> torch.Tensor:
        return (self.B @ self.A).transpose(0, 1)  # (L,D)

    def forward(self, prompt_embeds: torch.Tensor) -> torch.Tensor:
        """
        prompt_embeds: (B, L, D)
        returns: (B, L, D)
        """
        return prompt_embeds + self.delta().unsqueeze(0)
