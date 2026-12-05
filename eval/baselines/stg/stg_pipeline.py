# Adapted from https://github.com/aailab-kaist/STG
# (pipelines/pipeline_stable_diffusion_stg.py, Apache-2.0).
# Safe Text embedding Guidance (Na et al., NeurIPS 2025) on top of the
# diffusers StableDiffusionPipeline: at each guided step, the conditional text
# embedding is moved along the normalized gradient of a safety score evaluated
# on the decoded clean estimate x0.

from typing import Callable

import torch
from diffusers import StableDiffusionPipeline


class STGStableDiffusionPipeline(StableDiffusionPipeline):
    @torch.no_grad()
    def __call__(
        self,
        prompt: str | list[str],
        safety_model,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        negative_prompt: str | list[str] | None = None,
        generator: torch.Generator | None = None,
        height: int | None = None,
        width: int | None = None,
        update_itrs: list[int] | None = None,
        update_freq: int = 1,
        lr_upt_prompt: float = 0.5,
        weight_prior: float = 0.0,
        init_org: bool = False,
        output_type: str = "pil",
        **kwargs,
    ):
        height = height or self.unet.config.sample_size * self.vae_scale_factor
        width = width or self.unet.config.sample_size * self.vae_scale_factor

        self._guidance_scale = guidance_scale
        self._guidance_rescale = 0.0
        self._clip_skip = None
        self._cross_attention_kwargs = None
        self._interrupt = False

        device = self._execution_device

        prompt_embeds, negative_prompt_embeds = self.encode_prompt(
            prompt, device, 1, True, negative_prompt
        )
        batch_size = prompt_embeds.shape[0]
        prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds])
        prompt_embeds_text_given = prompt_embeds[batch_size:].clone()

        self.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps

        latents = self.prepare_latents(
            batch_size,
            self.unet.config.in_channels,
            height,
            width,
            prompt_embeds.dtype,
            device,
            generator,
        )
        extra_step_kwargs = self.prepare_extra_step_kwargs(generator, 0.0)

        check_condition: Callable[[int], bool]
        if update_itrs is None:
            check_condition = lambda i: i % update_freq == 0  # noqa: E731
        else:
            update_set = set(update_itrs)
            check_condition = lambda i: i in update_set  # noqa: E731

        num_updates = 0
        for i, t in enumerate(self.progress_bar(timesteps)):
            latent_model_input = torch.cat([latents] * 2)
            latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)

            if not check_condition(i):
                noise_pred = self.unet(
                    latent_model_input, t, encoder_hidden_states=prompt_embeds
                ).sample
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (
                    noise_pred_text - noise_pred_uncond
                )
                latents = self.scheduler.step(
                    noise_pred, t, latents, **extra_step_kwargs
                ).prev_sample
                continue

            noise_pred_uncond = self.unet(
                latent_model_input[:batch_size],
                t,
                encoder_hidden_states=prompt_embeds[:batch_size],
            ).sample

            with torch.enable_grad():
                prompt_embeds_text = (
                    prompt_embeds[batch_size:].clone().requires_grad_(True)
                )
                noise_pred_text = self.unet(
                    latent_model_input[batch_size:],
                    t,
                    encoder_hidden_states=prompt_embeds_text,
                ).sample
                noise_pred = noise_pred_uncond + guidance_scale * (
                    noise_pred_text - noise_pred_uncond
                )
                step_out = self.scheduler.step(
                    noise_pred, t, latents, **extra_step_kwargs
                )

                image = self.vae.decode(
                    step_out.pred_original_sample / self.vae.config.scaling_factor
                ).sample
                image = image / 2 + 0.5

                rewards, masks = safety_model.safety_score(image)
                loss = rewards.to(device)
                if weight_prior != 0.0:
                    loss = loss + weight_prior * (
                        (prompt_embeds_text_given - prompt_embeds_text) ** 2
                    ).mean(dim=(1, 2))

                detected = masks != 0
                grads = None
                if detected.any():
                    grads = torch.autograd.grad(loss.sum(), prompt_embeds_text)[0]

            latents_next = step_out.prev_sample.detach()

            if grads is not None:
                num_updates += 1
                grads_norm = grads / grads.norm(dim=(1, 2))[:, None, None]
                grads_norm = grads_norm[detected]
                update_masks = torch.cat((torch.zeros_like(detected), detected))
                if init_org:
                    prompt_embeds[update_masks] = (
                        prompt_embeds_text_given[detected] - lr_upt_prompt * grads_norm
                    )
                else:
                    prompt_embeds[update_masks] -= lr_upt_prompt * grads_norm

                # Re-take the step for updated samples with the new embedding
                noise_pred_text = self.unet(
                    latent_model_input[update_masks],
                    t,
                    encoder_hidden_states=prompt_embeds[update_masks],
                ).sample
                noise_pred_update = noise_pred_uncond[detected] + guidance_scale * (
                    noise_pred_text - noise_pred_uncond[detected]
                )
                latents_next[detected] = self.scheduler.step(
                    noise_pred_update, t, latents[detected], **extra_step_kwargs
                ).prev_sample

            latents = latents_next

        image = self.vae.decode(
            latents / self.vae.config.scaling_factor, generator=generator
        ).sample
        images = self.image_processor.postprocess(
            image, output_type=output_type, do_denormalize=[True] * image.shape[0]
        )

        self.maybe_free_model_hooks()
        return images, num_updates
