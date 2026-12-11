"""Exact existing device/seed functions; no Gradio or legacy model import."""

import os
import random

import numpy as np
import torch


def seed_everything(seed, deterministic=True):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    torch.use_deterministic_algorithms(deterministic, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic


def choose_device(request):
    choices = {
        "cpu": True,
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
    }
    if request == "auto":
        request = next(d for d in ("cuda", "mps", "cpu") if choices[d])
    if request not in choices or not choices[request]:
        raise ValueError(f"Requested device {request} unavailable; detected {choices}.")
    return torch.device(request)
