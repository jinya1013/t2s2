"""Generation speed-ups, selected by a '+'-joined string (runner option `speedup`).

Tokens:
  tf32  TF32 matmuls (cuDNN convs already use TF32 by default) and cudnn.benchmark
  w16   cast UNet, VAE and text encoder weights to bf16
  cl    channels_last memory format for UNet and VAE
  qkv   fuse Q, K, V projections into one GEMM (diffusers >= 0.26). Not in "fast":
        defenses that patch to_q/to_k/to_v at run time (SPM, GLoCE, CA, ...)
        would silently lose their edit.
  cmax  torch.compile(mode="max-autotune-no-cudagraphs") on the UNet
  c     torch.compile() default mode on the UNet
  vae   also compile the VAE decoder with the same mode

CUDA graphs (mode="max-autotune") are not offered: T2S2 backpropagates through the
VAE decoder and the UNet, which overwrites CUDA-graph output buffers.

Measured on one H200, one process,
with qkv: SD-v1.4 COCO 1.16 -> .27 s/image, T2S2-M P4D 3.21 -> 1.02 s/image.
"""

import torch
from loguru import logger

FAST = "tf32+w16+cl+c+vae"


def parse(spec: str | None) -> set[str]:
    if not spec:
        return set()
    if spec == "fast":
        spec = FAST
    return set(spec.split("+"))


def set_flags(toks: set[str]) -> None:
    if "tf32" in toks:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


def apply(baseline, spec: str | None) -> None:
    """Apply speed-ups to baseline.pipe (and modules the defense adds, see
    BaseDefense.cast_extra_modules)."""
    pipe = baseline.pipe
    toks = parse(spec)
    if not toks:
        return
    unknown = toks - {"tf32", "w16", "cl", "qkv", "cmax", "c", "vae"}
    if unknown:
        raise ValueError(f"unknown speedup tokens: {sorted(unknown)}")
    logger.info(f"Speed-ups: {sorted(toks)}")
    set_flags(toks)
    if "w16" in toks:
        for name in ("unet", "vae", "text_encoder"):
            m = getattr(pipe, name, None)
            if m is not None:
                m.to(torch.bfloat16)
        if hasattr(baseline, "cast_extra_modules"):
            baseline.cast_extra_modules(torch.bfloat16)
    if "cl" in toks:
        pipe.unet.to(memory_format=torch.channels_last)
        pipe.vae.to(memory_format=torch.channels_last)
    if "qkv" in toks:
        if hasattr(pipe, "fuse_qkv_projections"):
            pipe.fuse_qkv_projections()
        else:
            logger.warning("qkv: fuse_qkv_projections not available in this diffusers")
    mode = (
        "max-autotune-no-cudagraphs"
        if "cmax" in toks
        else "default"
        if "c" in toks
        else None
    )
    if mode is not None:
        import torch._inductor.config as ic

        ic.conv_1x1_as_mm = True
        if "cmax" in toks:  # exhaustive kernel tuning: minutes of compile per process
            ic.coordinate_descent_tuning = True
            ic.epilogue_fusion = False
            ic.coordinate_descent_check_all_directions = True
        pipe.unet = torch.compile(pipe.unet, mode=mode)
        if "vae" in toks:
            pipe.vae.decoder = torch.compile(pipe.vae.decoder, mode=mode)
