# based on https://github.com/hangligit/InterpretDiffusion/blob/main/utils_model.py
import torch

"""Based on the logic that only layers that requires grad are modified and thus saved"""


def load_weights(model, path):
    checkpoint = torch.load(path)
    model = _load_partial_state_dict(model, checkpoint)
    return model


def _load_partial_state_dict(model, checkpoint):
    """checkpoint has to totally match a subset of the model state dict"""
    model_dict = model.state_dict()
    model_dict.update(checkpoint)
    model.load_state_dict(model_dict)
    return model
