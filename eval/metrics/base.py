# eval/metrics/base.py
from abc import ABC, abstractmethod

from PIL import Image


class BaseMetric(ABC):
    def __init__(self, name: str | None = None):
        self._name = name

    @property
    def name(self) -> str:
        return self._name or self.__class__.__name__

    @abstractmethod
    def update(self, image: Image.Image, record: dict) -> None:
        """
        Extract features or calculate scores for a single sample.
        For FID, this stores the feature vector in self.features (list).
        """
        pass

    @abstractmethod
    def compute(self) -> dict:
        """
        Perform final calculations (e.g., FID distance, average score).
        """
        pass
