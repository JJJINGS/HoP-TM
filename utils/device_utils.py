import os
import random
import numpy as np
import torch

try:
    import torch_npu  # noqa: F401
    _HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()
except Exception:
    _HAS_NPU = False


def has_npu():
    return _HAS_NPU


def has_cuda():
    return torch.cuda.is_available()


def get_device_count():
    if _HAS_NPU:
        return torch.npu.device_count()
    if torch.cuda.is_available():
        return torch.cuda.device_count()
    return 0


def resolve_device(device_arg=None):
    """
    Resolve a device specification (None, int, str, or list of ints) into a torch.device string.
    Prefers Ascend NPU when available, then CUDA, then CPU.
    """
    if isinstance(device_arg, str):
        low = device_arg.strip().lower()
        if low in ("cpu",):
            return "cpu"
        if low.startswith(("npu", "cuda")):
            return device_arg.strip()
        if low.isdigit():
            idx = int(low)
        else:
            idx = 0
    elif isinstance(device_arg, (list, tuple)) and len(device_arg) > 0:
        idx = int(device_arg[0])
    elif isinstance(device_arg, int):
        idx = device_arg
    else:
        idx = 0

    if _HAS_NPU:
        count = torch.npu.device_count()
        idx = idx if 0 <= idx < count else 0
        torch.npu.set_device(idx)
        return f"npu:{idx}"
    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        idx = idx if 0 <= idx < count else 0
        return f"cuda:{idx}"
    return "cpu"


def seed_all(seed=0):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if _HAS_NPU:
        torch.npu.manual_seed(seed)
        torch.npu.manual_seed_all(seed)
