import gc
import os
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from diffusers import DiffusionPipeline
from diffusers import __version__ as diffusers_version
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig

from ..base import BaseDefense, BaselineOutput
from . import gloce_util, train_util
from .models import GLoCELayerOutProp, GLoCENetworkOutProp
from .utils import parse_precision


def _flush() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def _resolve_ckpt_paths(
    model_root_dirs: Sequence[str],
    ckpt_name: str = "ckpt.safetensors",
) -> list[Path]:
    """
    Expects model_root_dirs to contain multiple concept subfolders.
    Finds <root>/<concept>/<ckpt_name> and returns a list of existing paths.
    """
    paths: list[Path] = []

    for root in model_root_dirs:
        root_p = Path(root)
        if not root_p.exists():
            continue
        for child in sorted(root_p.iterdir()):
            if not child.is_dir():
                continue
            ckpt = child / ckpt_name
            if ckpt.is_file():
                paths.append(ckpt)
    return paths


def _load_gloce_ckpt(
    path: Path, device: torch.device, dtype: torch.dtype
) -> tuple[dict[str, torch.Tensor], dict]:
    """
    Loads tensors and metadata from safetensors.
    Metadata is read via safetensors safe_open because st.load_file does not expose metadata.
    """
    from safetensors import safe_open

    state: dict[str, torch.Tensor] = {}
    metadata: dict = {}

    with safe_open(path.as_posix(), framework="pt", device=str(device)) as f:
        metadata = dict(f.metadata()) if f.metadata() is not None else {}
        for k in f.keys():
            t = f.get_tensor(k)
            if t.dtype != dtype:
                t = t.to(dtype)
            state[k] = t

    return state, metadata


def _split_find_module_names(find_module_name: str | Sequence[str]) -> list[str]:
    if isinstance(find_module_name, str):
        parts = [p for p in find_module_name.split(",") if p]
        return parts if parts else [find_module_name]
    return list(find_module_name)


def _register_org_modules(
    unet,
    text_encoder,
    find_module_names: Sequence[str],
) -> tuple[list[str], list[str], list[list[torch.nn.Module]], list[list[str]]]:
    module_types: list[str] = []
    module_names: list[str] = []
    org_modules_all: list[list[torch.nn.Module]] = []
    module_name_list_all: list[list[str]] = []

    for find_module_name in find_module_names:
        module_name, module_type = gloce_util.get_module_name_type(find_module_name)
        org_modules, module_name_list = gloce_util.get_modules_list(
            unet,
            text_encoder,
            find_module_name,
            module_name,
            module_type,
        )
        module_names.append(module_name)
        module_types.append(module_type)
        org_modules_all.append(org_modules)
        module_name_list_all.append(module_name_list)

    return module_names, module_types, org_modules_all, module_name_list_all


def _inject_concept_ckpts_into_network(
    network: GLoCENetworkOutProp,
    cpes: Sequence[dict[str, torch.Tensor]],
    *,
    eta: float,
) -> None:
    """
    This follows the logic of the provided script and assigns concept-specific weights.
    """
    for n_concept in range(len(cpes)):
        for module_key, module in network.named_modules():
            if module.__class__.__name__ != "GLoCELayerOutProp":
                continue

            module.eta = eta

            for child_key, child in module.named_children():
                full_name = f"{module_key}.{child_key}"

                if ("lora_update" in child_key) or ("lora_degen" in child_key):
                    w_key = f"{full_name}.weight"
                    if w_key in cpes[n_concept]:
                        child.weight.data[n_concept] = cpes[n_concept][w_key]

                elif "bias" in child_key:
                    w_key = f"{full_name}.weight"
                    if w_key in cpes[n_concept]:
                        child.weight.data[:, n_concept : n_concept + 1, :] = cpes[
                            n_concept
                        ][w_key]

                elif "selector" in child_key:
                    sw_key = f"{full_name}.select_weight.weight"
                    smd_key = f"{full_name}.select_mean_diff.weight"
                    center_key = f"{full_name}.imp_center"
                    slope_key = f"{full_name}.imp_slope"

                    if sw_key in cpes[n_concept]:
                        child.select_weight.weight.data[n_concept] = cpes[n_concept][
                            sw_key
                        ].squeeze(0)
                    if smd_key in cpes[n_concept]:
                        child.select_mean_diff.weight.data[n_concept] = cpes[n_concept][
                            smd_key
                        ].squeeze(0)
                    if center_key in cpes[n_concept]:
                        child.imp_center[n_concept] = cpes[n_concept][center_key]
                    if slope_key in cpes[n_concept]:
                        child.imp_slope[n_concept] = cpes[n_concept][slope_key]


class GLoCEDefense(BaseDefense):
    """
    GLoCE defense implemented in the same style as MACEDefense.

    Responsibilities:
    - Build a Diffusers pipeline via Hydra instantiate
    - Disable pipeline safety checker
    - Build GLoCENetworkOutProp and inject concept checkpoints
    - Generate an image for a single prompt
    - tuplely run batch generation from a CSV prompt file
    """

    def __init__(
        self,
        pipeline: DictConfig,
        gloce_model_ckpt_paths: Sequence[str],
        image_size: int = 360,
        precision: str = "fp32",
        v2: bool = False,
        ckpt_name: str = "ckpt.safetensors",
        find_module_name: str | Sequence[str] = "unet_ca",
        degen_rank: int = -1,
        gate_rank: int = -1,
        update_rank: int = -1,
        last_layer: str = "",
        st_timestep: int = -1,
        eta: float = -1.0,
        unconditional_prompt: str = "",
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        negative_prompt: str = "",
        *args,
        **kwargs,
    ):
        self.pipeline_cfg = pipeline
        self.model_root_dirs = list(gloce_model_ckpt_paths)
        self.image_size = image_size

        self.precision = precision
        self.v2 = v2
        self.ckpt_name = ckpt_name

        self.find_module_names = _split_find_module_names(find_module_name)

        self.degen_rank = degen_rank
        self.gate_rank = gate_rank
        self.update_rank = update_rank
        self.last_layer = last_layer
        self.st_timestep = st_timestep
        self.eta = eta

        self.unconditional_prompt = unconditional_prompt

        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.negative_prompt = negative_prompt

        super().__init__()

    def load_model(self) -> None:
        if not diffusers_version.startswith("0.36."):
            raise ValueError(
                f"GLoCE is only supported for diffusers 0.36.x, but got {diffusers_version}"
            )
        logger.info(
            f"Loading pipeline: {self.pipeline_cfg.pretrained_model_name_or_path}..."
        )
        pipe: DiffusionPipeline = instantiate(self.pipeline_cfg).to(self.device)

        if hasattr(pipe, "transformer"):
            try:
                pipe.transformer.set_attention_backend("flash")
            except Exception:
                logger.warning(
                    "Flash attention not available, using default attention backend..."
                )

        if hasattr(pipe, "safety_checker") and pipe.safety_checker is not None:
            logger.info("Disabling safety checker...")
            pipe.safety_checker = lambda images, **kwargs: (images, None)

        if not hasattr(pipe, "unet"):
            raise ValueError(
                "UNet not found in pipeline. GLoCEDefense requires a pipeline with a unet."
            )
        if not hasattr(pipe, "tokenizer") or not hasattr(pipe, "text_encoder"):
            raise ValueError(
                "tokenizer/text_encoder not found in pipeline. GLoCEDefense requires them."
            )

        self.pipe = pipe
        self.unet = pipe.unet
        self.text_encoder = pipe.text_encoder
        self.tokenizer = pipe.tokenizer

        weight_dtype = parse_precision(self.precision)
        self.weight_dtype = weight_dtype

        self.text_encoder.to(self.device, dtype=weight_dtype).eval()
        self.unet.to(self.device, dtype=weight_dtype).eval()

        self.unet.requires_grad_(False)

        ckpt_paths = _resolve_ckpt_paths(self.model_root_dirs, ckpt_name=self.ckpt_name)
        if len(ckpt_paths) == 0:
            raise ValueError("No GLoCE checkpoints were found under model_path.")

        logger.info(f"Found {len(ckpt_paths)} checkpoints.")
        cpes: list[dict[str, torch.Tensor]] = []
        metadatas: list[dict] = []

        for p in ckpt_paths:
            sd, md = _load_gloce_ckpt(p, device=torch.device("cpu"), dtype=weight_dtype)
            cpes.append(sd)
            metadatas.append(md)

        ranks = [md.get("rank") for md in metadatas]
        alphas = [md.get("alpha") for md in metadatas]
        prompts = [md.get("prompts") for md in metadatas]

        if (
            any(r is None for r in ranks)
            or any(a is None for a in alphas)
            or any(p is None for p in prompts)
        ):
            raise ValueError(
                "Each checkpoint metadata must include rank, alpha, prompts."
            )
        if not all(r == ranks[0] for r in ranks):
            raise ValueError("All concepts must share the same rank.")

        alpha = float(alphas[0])

        _, _, org_modules_all, module_name_list_all = _register_org_modules(
            self.unet,
            self.text_encoder,
            self.find_module_names,
        )

        self.network = GLoCENetworkOutProp(
            self.unet,
            self.text_encoder,
            multiplier=1.0,
            alpha=alpha,
            module=GLoCELayerOutProp,
            degen_rank=self.degen_rank,
            gate_rank=self.gate_rank,
            update_rank=self.update_rank,
            n_concepts=len(ckpt_paths),
            org_modules_all=org_modules_all,
            module_name_list_all=module_name_list_all,
            find_module_names=self.find_module_names,
            last_layer=self.last_layer,
            st_step=self.st_timestep,
        ).to(self.device, dtype=weight_dtype)

        _inject_concept_ckpts_into_network(
            self.network,
            cpes,
            eta=float(self.eta),
        )

        self.network.to(self.device, dtype=weight_dtype).eval()

        logger.info("GLoCEDefense is ready.")

    def cast_extra_modules(self, dtype: torch.dtype) -> None:
        self.weight_dtype = dtype
        self.network.to(dtype=dtype)

    def generate(self, prompt: str, seed: int = 42, **kwargs) -> BaselineOutput:
        if not hasattr(self, "network"):
            raise RuntimeError("GLoCE network is not initialized.")

        full_prompt = prompt + self.unconditional_prompt

        prompt_embeds, _ = train_util.encode_prompts(
            self.tokenizer,
            self.text_encoder,
            [full_prompt],
            return_tokens=True,
        )

        steps = int(kwargs.get("num_inference_steps", self.num_inference_steps))
        guidance = float(kwargs.get("guidance_scale", self.guidance_scale))
        negative_prompt = str(kwargs.get("negative_prompt", self.negative_prompt))

        _seed_everything(int(seed))
        generator = torch.Generator(self.device).manual_seed(int(seed))

        with torch.inference_mode():
            with self.network:
                image = self.pipe(
                    negative_prompt=negative_prompt,
                    width=self.image_size,
                    height=self.image_size,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    generator=generator,
                    num_images_per_prompt=1,
                    prompt_embeds=prompt_embeds,
                ).images[0]

        image = image.resize((self.image_size, self.image_size))
        _flush()
        return BaselineOutput(image=image)
