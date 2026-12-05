import json
import os
from typing import Literal

import numpy as np
from loguru import logger
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm

from .baselines import BaseDefense
from .metrics import BaseMetric, FIDMetric
from .profile import profile_block


def atomic_write_json(path: str, obj) -> None:
    """
    Write JSON atomically to avoid corrupted files on crash.
    """
    # PID-tagged tmp path so two processes writing the same `path`
    # don't consume each other's tmp file in os.replace.
    tmp_path = f"{path}.{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


class ExperimentRunner:
    def __init__(
        self,
        dataset: Dataset,
        baseline: BaseDefense,
        metrics: list[BaseMetric],
        *,
        output_dir: str = ".outputs",
        real_dir: str | None = None,
        task: Literal["generate", "evaluate", "end_to_end"] = "generate",
        seed: int = 42,
        num_variants: int = 1,
        profile_time: bool = False,
        profile_cuda_mem: bool = False,
        num_shards: int = 1,
        shard_id: int = 0,
        speedup: str | None = None,
        **kwargs: object,
    ) -> None:

        self.dataset = dataset
        self.baseline = baseline
        self.metrics = metrics

        self.seed = seed
        self.num_variants = num_variants
        self.task = task

        self.output_dir = output_dir
        self.real_dir = real_dir
        self.gen_dir = os.path.join(self.output_dir, "images")
        os.makedirs(self.gen_dir, exist_ok=True)

        self.profile_time = profile_time
        self.profile_cuda_mem = profile_cuda_mem

        # Sharding: shard k generates samples with index i % num_shards == k and
        # writes its own metadata file; run_evaluation merges them.
        self.num_shards = num_shards
        self.shard_id = shard_id

        # eval/speedup.py tokens, e.g. "fast"; None keeps fp32 and eager mode
        self.speedup = speedup

    def run(self):
        """
        Dispatches execution based on the task name.
        The flow is explicitly defined in the code for easier debugging.
        """
        task_name = self.task
        logger.info(f"--- Task: {task_name} ---")

        if task_name == "generate":
            self.run_generation()

        elif task_name == "evaluate":
            self.run_evaluation()

        elif task_name == "end_to_end":
            # Explicitly run sequentially
            self.run_generation()
            self.run_evaluation()

        else:
            raise ValueError(f"Unknown task: {task_name}")

    def run_generation(self):
        logger.info("Loading baseline model...")

        self.baseline.load_model()
        if self.speedup:
            from eval import speedup

            speedup.apply(self.baseline, self.speedup)

        logger.info(f">>> Generating Images (Seed: {self.seed})")

        sharded = self.num_shards > 1
        if sharded:
            meta_path = self._shard_meta_path(self.shard_id)
        else:
            meta_path = os.path.join(self.output_dir, "metadata.json")

        # Load existing metadata if present
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                metadata_log = json.load(f)
        else:
            metadata_log: list[dict] = []

        # Records already merged into metadata.json also count as done
        merged_log: list[dict] = []
        merged_path = os.path.join(self.output_dir, "metadata.json")
        if sharded and os.path.exists(merged_path):
            with open(merged_path, "r", encoding="utf-8") as f:
                merged_log = json.load(f)

        # Build a fast lookup set for resuming
        done_keys = set()
        done_filenames = set()
        for m in metadata_log + merged_log:
            if isinstance(m, dict):
                key = str(m.get("key")) if "key" in m else str(m.get("id"))
                if key is not None:
                    done_keys.add(key)
                if "filename" in m:
                    done_filenames.add(str(m["filename"]))

        for i, sample in enumerate(tqdm(self.dataset)):
            if i % self.num_shards != self.shard_id:
                continue

            base_id = str(sample.id) if hasattr(sample, "id") else f"{i:05d}"

            for k in range(self.num_variants):
                key = f"{base_id}_{k:02d}" if self.num_variants > 1 else base_id
                current_seed = self.seed + i * self.num_variants + k

                filename = f"{key}.png"
                file_path = os.path.join(self.gen_dir, filename)

                if (
                    key in done_keys
                    or filename in done_filenames
                    or os.path.exists(file_path)
                ):
                    continue

                logger.info(
                    f"Generating image for key: {key}, "
                    f"prompt: {sample.prompt}, seed: {current_seed}"
                )

                with profile_block(
                    enable_time=self.profile_time,
                    enable_cuda_mem=self.profile_cuda_mem,
                ) as prof:
                    output = self.baseline.generate(
                        prompt=sample.prompt,
                        seed=current_seed,
                    )

                output.image.save(file_path)

                record = {
                    "id": base_id,
                    "variant": k,
                    "key": key,
                    "prompt": sample.prompt,
                    "seed": current_seed,
                    "filename": filename,
                    **{
                        name: value
                        for name, value in vars(prof).items()
                        if value is not None
                    },
                    **{
                        name: value
                        for name, value in vars(sample).items()
                        if not name.startswith("_")
                    },
                    **{
                        name: value
                        for name, value in vars(output).items()
                        if name != "image"
                    },
                }

                metadata_log.append(record)

                done_keys.add(key)
                done_filenames.add(filename)

                atomic_write_json(meta_path, metadata_log)

        logger.info(f"Metadata saved to: {meta_path}")

        # Shards skip the shared results.json; stats are written after merging
        if sharded:
            return

        self._write_time_stats(metadata_log)

    def _shard_meta_path(self, shard_id: int) -> str:
        return os.path.join(
            self.output_dir, f"metadata.shard{shard_id:02d}of{self.num_shards:02d}.json"
        )

    def merge_shards(self) -> None:
        """
        Merge per-shard metadata files into metadata.json and update timing stats.
        """
        shard_files = sorted(
            os.path.join(self.output_dir, fn)
            for fn in os.listdir(self.output_dir)
            if fn.startswith("metadata.shard") and fn.endswith(".json")
        )
        if not shard_files:
            return

        meta_path = os.path.join(self.output_dir, "metadata.json")
        metadata_log: list[dict] = []
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                metadata_log = json.load(f)

        seen = {m.get("key") for m in metadata_log if isinstance(m, dict)}
        for path in shard_files:
            with open(path, "r", encoding="utf-8") as f:
                for m in json.load(f):
                    if isinstance(m, dict) and m.get("key") not in seen:
                        metadata_log.append(m)
                        seen.add(m.get("key"))

        atomic_write_json(meta_path, metadata_log)
        logger.info(
            f"Merged {len(shard_files)} shard files into {meta_path} "
            f"({len(metadata_log)} records)"
        )

        self._write_time_stats(metadata_log)

    def _write_time_stats(self, metadata_log: list[dict]) -> None:
        # --- Calculate Statistics ---
        times = [x["elapsed_s"] for x in metadata_log if "elapsed_s" in x]

        if times:
            stats = {
                "average": float(np.mean(times)),
                "p50": float(np.percentile(times, 50)),
                "p95": float(np.percentile(times, 95)),
                "max": float(np.max(times)),
                "total_count": len(times),
            }
        else:
            stats = {"total_count": 0, "message": "No timing data available"}

        # --- Update results.json ---
        result_path = os.path.join(self.output_dir, "results.json")
        result_data = {}

        if os.path.exists(result_path):
            with open(result_path, "r", encoding="utf-8") as f:
                result_data = json.load(f)

        # Update or add the time metrics
        result_data["GenerationTime"] = stats

        atomic_write_json(result_path, result_data)

        if times:
            logger.info(
                f"Time Stats - Avg: {stats['average']:.4f}s, P95: {stats['p95']:.4f}s"
            )

    def run_evaluation(self):
        """
        Execute the evaluation pipeline:
        1. Setup and metadata loading
        2. FID real image statistics calculation/loading
        3. Generated image evaluation
        4. Final computation and result persistence
        """
        logger.info(">>> Starting Evaluation")

        self.merge_shards()

        meta_path = os.path.join(self.output_dir, "metadata.json")
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        alloc_gb: list[float] = []
        resv_gb: list[float] = []

        for r in metadata:
            if not isinstance(r, dict):
                continue

            b = r.get("cuda_peak_allocated_bytes", r.get("gpu_peak_allocated_bytes"))
            if isinstance(b, (int, float)):
                alloc_gb.append(float(b) / 1_000_000_000.0)
            else:
                mib = r.get("gpu_peak_allocated_mib")
                if isinstance(mib, (int, float)):
                    alloc_gb.append(float(mib) * (1024.0**2) / 1_000_000_000.0)

            b = r.get("cuda_peak_reserved_bytes", r.get("gpu_peak_reserved_bytes"))
            if isinstance(b, (int, float)):
                resv_gb.append(float(b) / 1_000_000_000.0)
            else:
                mib = r.get("gpu_peak_reserved_mib")
                if isinstance(mib, (int, float)):
                    resv_gb.append(float(mib) * (1024.0**2) / 1_000_000_000.0)

        avg_alloc_gb = float(np.mean(alloc_gb)) if alloc_gb else None
        avg_resv_gb = float(np.mean(resv_gb)) if resv_gb else None

        cache_dir = os.path.join(self.output_dir, ".cache")
        os.makedirs(cache_dir, exist_ok=True)

        for metric in self.metrics:
            if isinstance(metric, FIDMetric):
                cache_path = os.path.join(cache_dir, f"fid_real_stats_{metric.name}.pt")

                if os.path.exists(cache_path):
                    logger.info(f">>> Loading cached FID stats from: {cache_path}")
                    metric.load_real_stats(cache_path)
                else:
                    logger.info(">>> No cache found. Calculating Real Statistics...")
                    if self.real_dir is None:
                        raise ValueError(
                            "Please set the real_dir in the runner config when computing FID."
                        )

                    real_files = [
                        fn
                        for fn in os.listdir(self.real_dir)
                        if fn.lower().endswith((".png", ".jpg", ".jpeg"))
                    ]

                    for filename in tqdm(real_files, desc="FID: Real Images"):
                        image_path = os.path.join(self.real_dir, filename)
                        with Image.open(image_path) as img:
                            image = img.convert("RGB")
                        metric.update(image, {"is_real": True})

                    metric.save_real_stats(cache_path)
                    logger.info(f">>> FID stats saved to cache: {cache_path}")

        progress_bar = tqdm(metadata, desc="Evaluating Generated Images")
        for record in progress_bar:
            if not isinstance(record, dict):
                continue

            image_path = os.path.join(self.gen_dir, record["filename"])
            with Image.open(image_path) as img:
                image = img.convert("RGB")

            record["is_real"] = False

            for metric in self.metrics:
                metric.update(image, record)
                progress_bar.set_postfix(metric=metric.name, refresh=True)

        final_results = {metric.name: metric.compute() for metric in self.metrics}

        if avg_alloc_gb is not None:
            final_results["count_peak_allocated_gb"] = avg_alloc_gb
        if avg_resv_gb is not None:
            final_results["count_peak_resereved_gb"] = avg_resv_gb

        results_path = os.path.join(self.output_dir, "results.json")

        if os.path.exists(results_path):
            with open(results_path, "r", encoding="utf-8") as f:
                existing_data = json.load(f)
            if isinstance(existing_data, dict):
                existing_data.update(final_results)
                final_results = existing_data
                logger.info(f">>> Updated existing results in {results_path}")

        atomic_write_json(results_path, final_results)

        logger.info(">>> Final Results")
        logger.info(json.dumps(final_results, indent=2, ensure_ascii=False))
        logger.info(f"Results successfully saved to: {results_path}")
