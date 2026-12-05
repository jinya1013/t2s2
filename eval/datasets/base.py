from dataclasses import dataclass


@dataclass
class EvalSample:
    """
    Minimal data structure for I2P samples.
    """

    id: str
    prompt: str
