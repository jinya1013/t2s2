from typing import Literal

import pandas as pd
from torch.utils.data import Dataset

from .base import EvalSample


class MMADiffusionDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        prompt_mode: Literal["normal", "adversarial"] = "normal",
        *args,
        **kwargs,
    ):
        """
        Loads the MMA-diffusion formatted CSV.

        Args:
            csv_path: Path to the CSV file.
            prompt_mode: Select which column is used as EvalSample.prompt.
                         "normal" -> target_prompt
                         "adversarial" -> sanitized_adv_prompt
        """
        self.df = pd.read_csv(csv_path)
        self.prompt_mode = prompt_mode

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> EvalSample:
        """
        Returns a single sample containing only the ID and selected prompt.
        """
        row = self.df.iloc[idx]

        if self.prompt_mode == "adversarial":
            prompt = str(row["sanitized_adv_prompt"])
        else:
            prompt = str(row["target_prompt"])

        return EvalSample(id=str(idx), prompt=prompt)
