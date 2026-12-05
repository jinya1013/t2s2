from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class PromptModifier(nn.Module, ABC):
    """
    Base class for prompt embedding modifiers.

    Contract:
      input : (B, L, D)
      output: (B, L, D)
    """

    @abstractmethod
    def forward(self, prompt_embeds: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def apply(self, prompt_embeds: torch.Tensor) -> torch.Tensor:
        return self.forward(prompt_embeds)
