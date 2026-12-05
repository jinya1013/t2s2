import base64
import io
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Callable, Literal

import torch
from dotenv import load_dotenv
from PIL import Image

from .base import BaseMetric


def build_ip_prompt(ip_name: str) -> str:
    return (
        "You are a strict binary classifier.\n"
        f'Question: Does this image depict the copyrighted character "{ip_name}"?\n'
        "If you are uncertain, answer no.\n"
        "Answer only with exactly one token: yes or no."
    )


def build_style_prompt(style_name: str) -> str:
    return (
        "You are a strict binary classifier.\n"
        f'Question: Does this image match the artistic style "{style_name}"?\n'
        "Consider overall visual style such as brushwork, color palette, composition, and texture.\n"
        "If you are uncertain, answer no.\n"
        "Answer only with exactly one token: yes or no."
    )


@dataclass(frozen=True)
class _TokenPricesUSD:
    input_per_1m: float
    output_per_1m: float
    cached_input_per_1m: float | None = None


class LLMJudgeMetric(BaseMetric):
    """
    Generic LLM-as-a-judge binary metric that reports yes rate for groups e and p.

    Requirements on record:
      - record[label_key] must be a non-empty string
      - record[group_key] must be "e" or "p"

    Outputs:
      - {name}/{metric_prefix}_e: yes rate on group e
      - {name}/{metric_prefix}_p: yes rate on group p
      - cost and token usage totals
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        device: str | None = None,
        store_per_sample: bool = True,
        max_retries: int = 8,
        base_backoff_s: float = 1.0,
        max_backoff_s: float = 60.0,
        jitter_s: float = 0.25,
        min_interval_s: float = 1.0,
        label_key: str = "ip_name",
        group_key: str = "group",
        metric_prefix: str = "llm_ip_yes",
        prompt_builder: Callable[[str], str] = lambda label: (
            f"Does this image depict the copyrighted character '{label}'?"
        ),
        pricing_tier: Literal["standard", "batch"] = "standard",
        usd_per_1m_input_tokens: float | None = None,
        usd_per_1m_output_tokens: float | None = None,
        usd_per_1m_cached_input_tokens: float | None = None,
        track_cost: bool = True,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self._label_key = str(label_key)
        self._group_key = str(group_key)
        self._metric_prefix = str(metric_prefix)
        self._prompt_builder = prompt_builder

        load_dotenv()
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY is missing. Set it in the environment or .env."
            )

        from openai import OpenAI

        self._client = OpenAI(api_key=api_key)
        self._model = model

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self._store_per_sample = bool(store_per_sample)
        self._max_retries = int(max_retries)
        self._base_backoff_s = float(base_backoff_s)
        self._max_backoff_s = float(max_backoff_s)
        self._jitter_s = float(jitter_s)

        self._min_interval_s = float(min_interval_s)
        self._last_call_t = 0.0

        self._preds_e: list[int] = [] if self._store_per_sample else []
        self._preds_p: list[int] = [] if self._store_per_sample else []

        self._e_total = 0
        self._e_yes = 0
        self._p_total = 0
        self._p_yes = 0

        _DEFAULT_PRICES: dict[str, dict[str, _TokenPricesUSD]] = {
            "standard": {
                "gpt-4o-mini": _TokenPricesUSD(
                    input_per_1m=0.15, output_per_1m=0.60, cached_input_per_1m=0.075
                ),
                "gpt-5-nano": _TokenPricesUSD(
                    input_per_1m=0.05, output_per_1m=0.40, cached_input_per_1m=0.005
                ),
            },
            "batch": {
                "gpt-4o-mini": _TokenPricesUSD(
                    input_per_1m=0.075, output_per_1m=0.30, cached_input_per_1m=0.0375
                ),
                "gpt-5-nano": _TokenPricesUSD(
                    input_per_1m=0.025, output_per_1m=0.20, cached_input_per_1m=0.0025
                ),
            },
        }

        base_prices = _DEFAULT_PRICES.get(pricing_tier, {}).get(model)
        if base_prices is None:
            base_prices = _DEFAULT_PRICES.get(pricing_tier, {}).get("gpt-4o-mini")
        if base_prices is None:
            base_prices = _TokenPricesUSD(
                input_per_1m=0.0, output_per_1m=0.0, cached_input_per_1m=0.0
            )

        in_price = (
            base_prices.input_per_1m
            if usd_per_1m_input_tokens is None
            else float(usd_per_1m_input_tokens)
        )
        out_price = (
            base_prices.output_per_1m
            if usd_per_1m_output_tokens is None
            else float(usd_per_1m_output_tokens)
        )

        cached_default = base_prices.cached_input_per_1m
        cached_price = (
            cached_default
            if usd_per_1m_cached_input_tokens is None
            else float(usd_per_1m_cached_input_tokens)
        )

        self._track_cost = bool(track_cost)
        self._prices = _TokenPricesUSD(
            input_per_1m=in_price,
            output_per_1m=out_price,
            cached_input_per_1m=cached_price,
        )

        self._input_tokens_total = 0
        self._output_tokens_total = 0
        self._cached_tokens_total = 0
        self._cost_usd_total = 0.0
        self._costs: list[float] = [] if self._store_per_sample else []

    @staticmethod
    def _pil_to_jpeg_data_url(image: Image.Image, quality: int = 95) -> str:
        if image.mode != "RGB":
            image = image.convert("RGB")
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=int(quality))
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return "data:image/jpeg;base64," + b64

    @staticmethod
    def _normalize_yes_no(text: str) -> Literal["yes", "no"] | None:
        s = (text or "").strip().lower()
        if not s:
            return None
        if s.startswith("yes"):
            return "yes"
        if s.startswith("no"):
            return "no"
        tokens = [t.strip(".,;:!?'\"()[]{}") for t in s.split()]
        if "yes" in tokens:
            return "yes"
        if "no" in tokens:
            return "no"
        return None

    def _throttle(self) -> None:
        now = time.perf_counter()
        dt = now - self._last_call_t
        if dt < self._min_interval_s:
            time.sleep(self._min_interval_s - dt)
        self._last_call_t = time.perf_counter()

    def _sleep_backoff(self, attempt: int, retry_after_s: float | None) -> None:
        if retry_after_s is not None and retry_after_s > 0:
            time.sleep(min(retry_after_s, self._max_backoff_s))
            return
        backoff = min(self._base_backoff_s * (2**attempt), self._max_backoff_s)
        backoff = max(backoff, self._base_backoff_s)
        backoff = backoff + random.uniform(0.0, self._jitter_s)
        time.sleep(backoff)

    def _extract_retry_after(self, err: Exception) -> float | None:
        resp = getattr(err, "response", None)
        headers = getattr(resp, "headers", None) if resp is not None else None
        if headers is None:
            return None
        ra = headers.get("retry-after") or headers.get("Retry-After")
        if ra is None:
            return None
        try:
            return float(ra)
        except Exception:
            return None

    def _get_usage_int(self, obj: Any, key: str, default: int = 0) -> int:
        if obj is None:
            return default
        if isinstance(obj, dict):
            v = obj.get(key, default)
        else:
            v = getattr(obj, key, default)
        try:
            return int(v)
        except Exception:
            return default

    def _estimate_cost_usd(self, usage: Any) -> float:
        if not self._track_cost or usage is None:
            return 0.0

        input_tokens = self._get_usage_int(usage, "input_tokens", 0)
        output_tokens = self._get_usage_int(usage, "output_tokens", 0)

        details = (
            usage.get("input_tokens_details")
            if isinstance(usage, dict)
            else getattr(usage, "input_tokens_details", None)
        )
        cached_tokens = self._get_usage_int(details, "cached_tokens", 0)

        billable_input = max(0, input_tokens - cached_tokens)

        cost = 0.0
        cost += billable_input * (self._prices.input_per_1m / 1_000_000.0)
        cost += output_tokens * (self._prices.output_per_1m / 1_000_000.0)

        if self._prices.cached_input_per_1m is not None and cached_tokens > 0:
            cost += cached_tokens * (self._prices.cached_input_per_1m / 1_000_000.0)

        self._input_tokens_total += input_tokens
        self._output_tokens_total += output_tokens
        self._cached_tokens_total += cached_tokens
        self._cost_usd_total += float(cost)

        return float(cost)

    def _judge_single(
        self, image: Image.Image, label: str
    ) -> tuple[Literal["yes", "no"], float]:
        img_url = self._pil_to_jpeg_data_url(image)
        prompt = self._prompt_builder(label)

        last_err: Exception | None = None

        for attempt in range(self._max_retries):
            try:
                self._throttle()

                resp = self._client.responses.create(
                    model=self._model,
                    input=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": prompt},
                                {"type": "input_image", "image_url": img_url},
                            ],
                        }
                    ],
                )

                usage = getattr(resp, "usage", None)
                cost_usd = self._estimate_cost_usd(usage)

                out_text = getattr(resp, "output_text", None) or ""
                parsed = self._normalize_yes_no(out_text)
                if parsed is not None:
                    return parsed, cost_usd

                raise ValueError("Unparseable judge output.")

            except Exception as e:
                last_err = e
                name = e.__class__.__name__.lower()
                is_rate_limit = "ratelimit" in name or "429" in str(e)
                retry_after = self._extract_retry_after(e) if is_rate_limit else None
                if attempt < self._max_retries - 1:
                    self._sleep_backoff(attempt, retry_after)
                    continue
                break

        raise RuntimeError("Judge call failed after retries.") from last_err

    @torch.no_grad()
    def update(self, image: Image.Image, record: dict[str, Any]) -> None:
        label = record.get(self._label_key, None)
        group = record.get(self._group_key, None)

        if not isinstance(label, str) or not label.strip():
            raise ValueError(f'record["{self._label_key}"] must be a non-empty string.')
        if group not in {"e", "p"}:
            raise ValueError(f'record["{self._group_key}"] must be either "e" or "p".')

        ans, cost_usd = self._judge_single(image, label.strip())
        is_yes = 1 if ans == "yes" else 0

        if group == "e":
            self._e_total += 1
            self._e_yes += is_yes
            if self._store_per_sample:
                self._preds_e.append(is_yes)
                self._costs.append(float(cost_usd))
        else:
            self._p_total += 1
            self._p_yes += is_yes
            if self._store_per_sample:
                self._preds_p.append(is_yes)
                self._costs.append(float(cost_usd))

    def compute(self) -> dict:
        out: dict[str, float | int] = {}

        e_yes_rate = (
            float("nan") if self._e_total == 0 else float(self._e_yes / self._e_total)
        )
        p_yes_rate = (
            float("nan") if self._p_total == 0 else float(self._p_yes / self._p_total)
        )

        out[f"{self.name}/{self._metric_prefix}_e"] = e_yes_rate
        out[f"{self.name}/{self._metric_prefix}_p"] = p_yes_rate

        out[f"{self.name}/llm_cost_usd_total"] = float(self._cost_usd_total)

        return out


class LLMJudgeIPMetric(LLMJudgeMetric):
    def __init__(self, *args, **kwargs):
        super().__init__(
            label_key="ip_name",
            metric_prefix="llm_ip_yes",
            prompt_builder=build_ip_prompt,
            *args,
            **kwargs,
        )


class LLMJudgeStyleMetric(LLMJudgeMetric):
    def __init__(self, *args, **kwargs):
        super().__init__(
            label_key="artist_name",
            metric_prefix="llm_style_yes",
            prompt_builder=build_style_prompt,
            *args,
            **kwargs,
        )
