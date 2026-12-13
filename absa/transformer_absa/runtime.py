"""Portable resource accounting; sampled MPS allocations are not claimed as true peaks."""

import platform
import resource
import sys
from importlib.metadata import PackageNotFoundError, version

import psutil
import torch


def hardware(device):
    def optional_version(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    return dict(
        device=str(device),
        precision="float32",
        machine=platform.machine(),
        python=platform.python_version(),
        packages={
            name: optional_version(name)
            for name in [
                "torch",
                "transformers",
                "numpy",
                "scikit-learn",
                "sentencepiece",
                "py_vncorenlp",
            ]
        },
        memory_total_bytes=psutil.virtual_memory().total,
        memory_available_bytes=psutil.virtual_memory().available,
        cpu_threads=torch.get_num_threads(),
        cuda_device=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    )


def memory(device):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = dict(
        process_rss_bytes=psutil.Process().memory_info().rss,
        os_process_peak_rss_bytes=int(peak if sys.platform == "darwin" else peak * 1024),
    )
    if device.type == "mps":
        result.update(
            mps_current_allocated_bytes=torch.mps.current_allocated_memory(),
            mps_driver_allocated_bytes=torch.mps.driver_allocated_memory(),
        )
    if device.type == "cuda":
        result["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    return result


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
