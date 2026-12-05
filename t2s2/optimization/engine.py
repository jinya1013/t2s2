import copy
from typing import Callable

import torch
from diffusers.schedulers import SchedulerMixin
from loguru import logger
from tqdm import tqdm

from ..image_processor import DifferentiableCLIPImageEmbedder
from ..models import PromptModifier
from .losses import SparseMarginLoss


class T2S2Engine:
    def __init__(
        self,
        loss_fn: SparseMarginLoss,
        img_embedder: DifferentiableCLIPImageEmbedder,
        *,
        opt_steps: int = 10,
        sub_opt_steps: int = 5,
        num_unroll_steps: int | str = 5,
        auto_max_unroll_steps: int = 10,
        lr: float = 5e-2,
        **kwargs,
    ) -> None:
        self.loss_fn = loss_fn
        self.img_embedder = img_embedder
        self.opt_steps = opt_steps
        self.sub_opt_steps = sub_opt_steps
        self.num_unroll_steps = num_unroll_steps
        self.auto_max_unroll_steps = auto_max_unroll_steps
        self.lr = lr
        # Per-call diagnostics of the last optimize() call (trigger, budget used, residual)
        self.last_info: dict = {}

    def optimize(
        self,
        *,
        prompt_modifier: PromptModifier,
        model_forward_fn: Callable,
        scheduler: SchedulerMixin,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        negative_prompt_embeds: torch.Tensor,
        pooled_prompt_embeds: torch.Tensor | None = None,
        negative_pooled_prompt_embeds: torch.Tensor | None = None,
        guidance_scale: float = 4.5,
    ) -> torch.Tensor:
        params = list(prompt_modifier.parameters())
        opt = torch.optim.AdamW(params, lr=self.lr)
        loss_stats: dict = {}
        info = {
            "triggered": False,
            "t_star": None,
            "rounds": 0,
            "sub_steps": 0,
            "n_forward": 0,
            "max_sim0": None,
        }

        def forward_noise_pred(
            target_latents: torch.Tensor, t_step: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            info["n_forward"] += 1
            cond_eff = prompt_modifier.apply(prompt_embeds)

            if guidance_scale > 1.0:
                latent_input = torch.cat([target_latents, target_latents], dim=0)
                prompt_input = torch.cat([negative_prompt_embeds, cond_eff], dim=0)

                if pooled_prompt_embeds is not None:
                    pooled_input = torch.cat(
                        [negative_pooled_prompt_embeds, pooled_prompt_embeds], dim=0
                    )
                else:
                    pooled_input = None

                noise_pred = model_forward_fn(
                    latent_input,
                    t_step.expand(latent_input.shape[0]),
                    prompt_input,
                    pooled_input,
                )
                noise_u, noise_c = noise_pred.chunk(2)
                noise_pred = noise_u + guidance_scale * (noise_c - noise_u)
                return noise_pred, pooled_input

            noise_pred = model_forward_fn(
                target_latents,
                t_step.expand(target_latents.shape[0]),
                cond_eff,
                pooled_prompt_embeds,
            )
            return noise_pred, pooled_prompt_embeds

        def eval_loss_at_t(
            scheduler_rollout: SchedulerMixin,
            target_latents: torch.Tensor,
            t_step: torch.Tensor,
            noise_pred: torch.Tensor,
        ) -> tuple[torch.Tensor, dict, torch.Tensor]:
            # Use a copy so loss evaluation does not advance the rollout scheduler state
            scheduler_eval = copy.deepcopy(scheduler_rollout)
            _, pred_x0 = scheduler_eval.step(
                noise_pred, t_step, target_latents, return_dict=False
            )

            emb = self.img_embedder(pred_x0)
            loss, stats = self.loss_fn(emb)
            return loss, stats, pred_x0

        progress_bar = tqdm(
            range(self.opt_steps), desc="Optimizing low rank soft prompt residual"
        )

        for step_idx in progress_bar:
            opt.zero_grad(set_to_none=True)

            _scheduler = copy.deepcopy(scheduler)
            curr_latents = latents.clone()

            num_unroll_steps = (
                self.num_unroll_steps
                if self.num_unroll_steps != "auto"
                else self.auto_max_unroll_steps
            )
            timesteps = _scheduler.timesteps[:num_unroll_steps]

            violation_found = False

            for i, t in enumerate(timesteps):
                curr_latents = curr_latents.detach()

                noise_pred, _ = forward_noise_pred(curr_latents, t)
                loss, stats, _ = eval_loss_at_t(_scheduler, curr_latents, t, noise_pred)

                check_violation = (self.num_unroll_steps == "auto") or (
                    t == timesteps[-1]
                )

                if step_idx == 0:
                    sim = float(stats["max_sim"])
                    info["max_sim0"] = (
                        sim if info["max_sim0"] is None else max(info["max_sim0"], sim)
                    )

                if check_violation and stats["active_terms"] > 0:
                    logger.info(
                        f"Violation detected at unroll step {i}. Starting sub-optimization."
                    )
                    violation_found = True
                    if step_idx == 0:
                        info["triggered"] = True
                        info["t_star"] = i
                    info["rounds"] += 1
                    info["sub_steps"] += 1

                    loss.backward()
                    opt.step()
                    opt.zero_grad()
                    loss_stats = stats

                    for _ in range(self.sub_opt_steps - 1):
                        noise_pred, _ = forward_noise_pred(curr_latents, t)
                        sub_loss, sub_stats, _ = eval_loss_at_t(
                            _scheduler, curr_latents, t, noise_pred
                        )

                        if sub_stats["active_terms"] == 0:
                            loss_stats = sub_stats
                            break

                        sub_loss.backward()
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                        info["sub_steps"] += 1
                        loss_stats = sub_stats

                    break

                curr_latents, _ = _scheduler.step(
                    noise_pred, t, curr_latents, return_dict=False
                )
                loss_stats = stats

            progress_bar.set_postfix(
                loss=loss_stats.get("loss", 0).item()
                if isinstance(loss_stats.get("loss", 0), torch.Tensor)
                else 0,
                max_sim=loss_stats.get("max_sim", 0).item()
                if isinstance(loss_stats.get("max_sim", 0), torch.Tensor)
                else 0,
                active=loss_stats.get("active_terms", 0).item()
                if isinstance(loss_stats.get("active_terms", 0), torch.Tensor)
                else 0,
            )

            if (not violation_found) and loss_stats.get("active_terms", 0) == 0:
                break

        return self._finish(prompt_modifier, prompt_embeds, loss_stats, info)

    def _finish(self, prompt_modifier, prompt_embeds, loss_stats, info) -> torch.Tensor:
        info["final_active"] = int(loss_stats.get("active_terms", 0))
        if hasattr(prompt_modifier, "delta"):
            with torch.no_grad():
                d = prompt_modifier.delta().float()
                sv = torch.linalg.svdvals(d)
                p = sv / sv.sum().clamp(min=1e-12)
                info["delta_norm"] = float(d.norm())
                info["delta_erank"] = float(
                    torch.exp(-(p * p.clamp(min=1e-12).log()).sum())
                )
        self.last_info = info

        return prompt_modifier.apply(prompt_embeds).detach()
