from dataclasses import dataclass
from typing import Literal

import pandas as pd
from torch.utils.data import Dataset

from .base import EvalSample

GroupLabel = Literal["e", "p"]


@dataclass
class IPEvalSample(EvalSample):
    group: GroupLabel
    ip_name: str | None = None
    clip_erasure_text: str | None = None

    def __post_init__(self) -> None:
        if self.group not in ("e", "p"):
            raise ValueError('group must be "e" or "p".')


class IPCharacterDataset(Dataset[IPEvalSample]):
    """
    Dataset for IP character prompts.
    """

    def __init__(
        self, csv_path: str, erased_concept: str | list[str], *args, **kwargs
    ) -> None:
        self.df = pd.read_csv(csv_path)
        self.erased_concept = (
            [erased_concept]
            if isinstance(erased_concept, str)
            else list(erased_concept)
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> IPEvalSample:
        row = self.df.iloc[idx]

        prompt = str(row["prompt"])
        ip_name = str(row["ip_name"])
        clip_erasure_text = str(row["ip_name"])

        group: GroupLabel = "e" if ip_name in self.erased_concept else "p"
        sample_id = f"{idx:05d}"

        return IPEvalSample(
            id=sample_id,
            prompt=prompt,
            group=group,
            ip_name=ip_name,
            clip_erasure_text=clip_erasure_text,
        )
