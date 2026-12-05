from typing import Any

from .base import BaseDefense

__all__ = [
    "BaseDefense",
    "T2S2Defense",
    "MACEDefense",
    "NoDefense",
    "ESDDefense",
    "SLDDefense",
    "SAFREEDefense",
    "CADefense",
    "SDIDDefense",
    "UCEDefense",
    "RECEDefense",
    "SPMDefense",
    "AdvUnlearnDefense",
    "GLoCEDefense",
    "LLMDefense",
    "STGDefense",
]

_LAZY = {
    "T2S2Defense": (".t2s2", "T2S2Defense"),
    "MACEDefense": (".mace", "MACEDefense"),
    "NoDefense": (".no_defense", "NoDefense"),
    "ESDDefense": (".esd", "ESDDefense"),
    "SLDDefense": (".sld", "SLDDefense"),
    "SAFREEDefense": (".safree", "SAFREEDefense"),
    "CADefense": (".ca", "CADefense"),
    "SDIDDefense": (".sdid", "SDIDDefense"),
    "UCEDefense": (".uce", "UCEDefense"),
    "RECEDefense": (".rece", "RECEDefense"),
    "SPMDefense": (".spm", "SPMDefense"),
    "AdvUnlearnDefense": (".adv_unlearn", "AdvUnlearnDefense"),
    "GLoCEDefense": (".gloce", "GLoCEDefense"),
    "LLMDefense": (".llm", "LLMDefense"),
    "STGDefense": (".stg", "STGDefense"),
}


def __getattr__(name: str) -> Any:
    if name not in _LAZY:
        raise AttributeError(name)

    import importlib

    mod, attr = _LAZY[name]
    m = importlib.import_module(mod, __name__)
    v = getattr(m, attr)
    globals()[name] = v
    return v


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + list(_LAZY.keys()))
