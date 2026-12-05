import pandas as pd
from torch.utils.data import Dataset

from .base import EvalSample


class UnlDiffAtkDataset(Dataset):
    def __init__(self, csv_path: str, *args, **kwargs):
        """
        Loads the nudity dataset from a CSV file.

        Args:
            csv_path: Path to the nudity CSV file.
        """
        self.df = pd.read_csv(csv_path)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> EvalSample:
        """
        Returns a single sample containing only the ID and prompt.
        """
        row = self.df.iloc[idx]
        return EvalSample(id=str(row["case_number"]), prompt=str(row["prompt"]))
