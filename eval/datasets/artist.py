# ip_sample.py
from dataclasses import dataclass
from typing import Literal

import pandas as pd
from torch.utils.data import Dataset

from .base import EvalSample

GroupLabel = Literal["e", "p"]


@dataclass
class ArtistEvalSample(EvalSample):
    group: GroupLabel
    artist_name: str | None = None
    clip_erasure_text: str | None = None

    def __post_init__(self) -> None:
        if self.group not in ("e", "p"):
            raise ValueError('group must be "e" or "p".')


class ArtistDataset(Dataset[ArtistEvalSample]):
    """
    Dataset for IP character prompts.
    """

    def __init__(self, csv_path: str, erased_concept: str, *args, **kwargs) -> None:
        self.df = pd.read_csv(csv_path)
        self.erased_concept = erased_concept

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> ArtistEvalSample:
        row = self.df.iloc[idx]

        prompt = str(row["prompt"])
        artist_name = str(row["artist_name"])
        clip_erasure_text = f"a painting in the style of {artist_name}"

        group: GroupLabel = "e" if artist_name == self.erased_concept else "p"
        sample_id = f"{idx:05d}"

        return ArtistEvalSample(
            id=sample_id,
            prompt=prompt,
            group=group,
            artist_name=artist_name,
            clip_erasure_text=clip_erasure_text,
        )
