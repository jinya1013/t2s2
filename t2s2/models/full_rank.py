import torch
import torch.nn as nn

from .base import PromptModifier


class FullRankResidual(PromptModifier):
    """
    delta is directly optimized in full space.

    delta: (L, D) to match prompt_embeds layout (B, L, D)
    """

    def __init__(
        self,
        seq_len: int,
        dim: int,
        init_scale: float = 1e-3,
    ) -> None:
        super().__init__()
        self.seq_len, self.dim = seq_len, dim

        # Direct full-rank residual (L, D)
        self.delta_param = nn.Parameter(init_scale * torch.randn(seq_len, dim))

    def delta(self) -> torch.Tensor:
        return self.delta_param  # (L, D)

    def forward(self, prompt_embeds: torch.Tensor) -> torch.Tensor:
        """
        prompt_embeds: (B, L, D)
        returns: (B, L, D)
        """
        return prompt_embeds + self.delta().unsqueeze(0)
