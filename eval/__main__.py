import hydra
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from .runner import ExperimentRunner


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig):
    runner: ExperimentRunner = instantiate(cfg)
    runner.run()


if __name__ == "__main__":
    OmegaConf.register_new_resolver("torch", lambda attr: getattr(torch, attr))
    main()
