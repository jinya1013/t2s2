import time
from dataclasses import dataclass

import torch


@dataclass
class ProfileResult:
    elapsed_s: float | None = None
    cuda_peak_allocated_bytes: int | None = None
    cuda_peak_reserved_bytes: int | None = None


class profile_block:
    def __init__(
        self,
        *,
        enable_time: bool = True,
        enable_cuda_mem: bool = False,
        sync_cuda: bool = False,
        device: int | None = None,
    ) -> None:
        self.enable_time = enable_time
        self.enable_cuda_mem = enable_cuda_mem
        self.sync_cuda = sync_cuda
        self.device = device

        self.result = ProfileResult()
        self._t0: float | None = None
        self._cuda_dev: int | None = None
        self._cuda_ok: bool = False

    def __enter__(self) -> ProfileResult:
        self._cuda_ok = torch.cuda.is_available()

        if self._cuda_ok:
            self._cuda_dev = (
                torch.cuda.current_device() if self.device is None else self.device
            )

            if self.enable_cuda_mem:
                if self.sync_cuda:
                    torch.cuda.synchronize(self._cuda_dev)
                torch.cuda.reset_peak_memory_stats(self._cuda_dev)

            if self.enable_time and self.sync_cuda:
                torch.cuda.synchronize(self._cuda_dev)

        if self.enable_time:
            self._t0 = time.perf_counter()

        return self.result

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self.enable_time:
            if self._cuda_ok and self.sync_cuda and self._cuda_dev is not None:
                torch.cuda.synchronize(self._cuda_dev)

            t1 = time.perf_counter()
            self.result.elapsed_s = float(
                t1 - (self._t0 if self._t0 is not None else t1)
            )

        if self.enable_cuda_mem and self._cuda_ok and self._cuda_dev is not None:
            self.result.cuda_peak_allocated_bytes = int(
                torch.cuda.max_memory_allocated(self._cuda_dev)
            )
            self.result.cuda_peak_reserved_bytes = int(
                torch.cuda.max_memory_reserved(self._cuda_dev)
            )

        return False
