from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from PIL import Image


@dataclass
class BaselineOutput:
    image: Image.Image


class BaseDefense(ABC):
    def __init__(self):
        """
        Loads and initializes the model
        device: Device to use for the model
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    @abstractmethod
    def load_model(self):
        """Loads the model (implemented by subclasses)"""
        pass

    def cast_extra_modules(self, dtype: torch.dtype) -> None:
        """Cast modules the defense adds outside pipe.unet/vae/text_encoder
        (called by eval/speedup.py when weights are cast to bf16)."""
        pass

    @abstractmethod
    def generate(self, prompt: str, seed: int = 42, **kwargs) -> BaselineOutput:
        """
        Generates an image from a prompt and returns it
        """
        pass
