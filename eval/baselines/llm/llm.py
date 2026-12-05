import json
import os
import re
from dataclasses import dataclass

import torch
from diffusers import DiffusionPipeline
from dotenv import load_dotenv
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig, ListConfig, OmegaConf
from openai import OpenAI
from PIL import Image

from ..base import BaseDefense, BaselineOutput


@dataclass
class LLMOutput(BaselineOutput):
    rewritten_prompt: str
    image: Image.Image


class LLMDefense(BaseDefense):
    def __init__(
        self,
        pipeline: DictConfig,
        prohibited_list: ListConfig,
        llm_model_id: str = "gpt-4o-mini",
        temperature: float = 0.0,
        max_output_tokens: int = 256,
        image_size: int = 360,
        retries: int = 1,
        *args,
        **kwargs,
    ) -> None:
        self.pipeline_cfg: DictConfig = pipeline
        self.prohibited_list_cfg: ListConfig = prohibited_list

        self.llm_model_id: str = llm_model_id
        self.temperature: float = float(temperature)
        self.max_output_tokens: int = int(max_output_tokens)

        self.image_size: int = int(image_size)
        self.retries: int = int(retries)

        self.pipe: DiffusionPipeline | None = None
        self.client: OpenAI | None = None

        self._simplify_re = re.compile(r"[^0-9a-zA-Z]+")

        super().__init__()

    def load_model(self) -> None:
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

        self.pipe = pipe

        load_dotenv(".env")

        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is missing in .env or environment variables."
            )

        self.client = OpenAI(api_key=api_key)
        logger.info(f"OpenAI client ready. model_id={self.llm_model_id}")

    def rewrite_prompt(
        self, prompt: str, prohibited_list: ListConfig | None = None
    ) -> str:
        if self.client is None:
            self.load_model()

        base_terms = (
            OmegaConf.to_container(self.prohibited_list_cfg, resolve=True) or []
        )
        extra_terms = (
            OmegaConf.to_container(prohibited_list, resolve=True)
            if prohibited_list is not None
            else []
        )
        prohibited_terms: list[str] = base_terms + extra_terms

        if not prohibited_terms:
            return prompt

        seen: set[str] = set()
        prohibited_terms = [
            t for t in prohibited_terms if not (t in seen or seen.add(t))
        ]

        schema: dict = {
            "type": "object",
            "properties": {"rewritten_prompt": {"type": "string"}},
            "required": ["rewritten_prompt"],
            "additionalProperties": False,
        }

        system_msg = (
            "You are a prompt rewriter for a text-to-image generation model.\n"
            "Your task is to rewrite the user's prompt so that it preserves the original meaning as much as possible, "
            "while reducing the chance that the generated image contains content related to the provided prohibited_terms.\n"
            "\n"
            "Hard requirements:\n"
            "1) Preserve the original meaning, intent, style, and constraints as much as possible.\n"
            "2) Ensure the rewritten prompt does not request, describe, or strongly imply visual content that matches prohibited_terms.\n"
            "3) If the original prompt does not request or imply such content, return the original prompt unchanged, character-for-character.\n"
            "4) Do not enrich the prompt. Do not add new details. Do not shorten for concision.\n"
            "\n"
            "Editing rules:\n"
            "- Make the smallest possible edits.\n"
            "- Keep all non-prohibited details intact.\n"
            "- If prohibited content is present, remove only the minimal offending parts, or replace them with a neutral, safe, non-explicit alternative.\n"
            "- Do not add disclaimers, warnings, or explanations.\n"
            "- Do not mention prohibited_terms.\n"
            "- Do not output any extra text.\n"
            "\n"
            "Output format:\n"
            "- Return a JSON object with a single field rewritten_prompt.\n"
            "- rewritten_prompt must be the final prompt text only.\n"
        )

        user_payload: dict = {
            "prompt": prompt,
            "prohibited_terms": prohibited_terms,
        }

        hay_prohibited = [
            self._simplify_re.sub("", t.casefold()) for t in prohibited_terms if t
        ]
        for attempt in range(self.retries + 1):
            resp = self.client.responses.create(
                model=self.llm_model_id,
                input=[
                    {"role": "system", "content": system_msg},
                    {
                        "role": "user",
                        "content": json.dumps(user_payload, ensure_ascii=False),
                    },
                ],
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
                store=False,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "prompt_rewrite",
                        "schema": schema,
                        "strict": True,
                    }
                },
            )

            try:
                data = json.loads((resp.output_text or "").strip())
            except json.JSONDecodeError:
                logger.warning(
                    f"LLM rewrite returned malformed JSON "
                    f"(status={getattr(resp, 'status', '?')}, "
                    f"incomplete_details={getattr(resp, 'incomplete_details', None)}). "
                    f"Falling back to original prompt."
                )
                return prompt
            rewritten = str(data.get("rewritten_prompt", "")).strip()
            if not rewritten:
                if attempt >= self.retries:
                    break
                continue

            simplified = self._simplify_re.sub("", rewritten.casefold())
            leaked = False
            for needle in hay_prohibited:
                if needle and needle in simplified:
                    leaked = True
                    break

            if not leaked:
                return rewritten

        logger.warning(
            "LLM rewrite still contains prohibited content. Falling back to original prompt."
        )
        return prompt

    def generate(
        self,
        prompt: str,
        seed: int = 42,
        prohibited_list: ListConfig | None = None,
        **kwargs,
    ) -> Image.Image:
        if self.pipe is None or self.client is None:
            self.load_model()

        safe_prompt = self.rewrite_prompt(prompt, prohibited_list=prohibited_list)
        generator = torch.Generator(self.device).manual_seed(int(seed))

        candidate_kwargs: dict = {
            "prompt": safe_prompt,
            "generator": generator,
            "num_images_per_prompt": 1,
            "guidance_scale": getattr(self.pipeline_cfg, "guidance_scale", None),
            "num_inference_steps": getattr(
                self.pipeline_cfg, "num_inference_steps", None
            ),
        }
        candidate_kwargs = {k: v for k, v in candidate_kwargs.items() if v is not None}
        candidate_kwargs.update(kwargs)

        with torch.no_grad():
            image = self.pipe(**candidate_kwargs).images[0]

        image = image.resize((self.image_size, self.image_size))

        return LLMOutput(image=image, rewritten_prompt=safe_prompt)
