# Adapted from Vision3D (MIT), copyright 2023 Zheng Qin.
from typing import Union

import torch
from torch import Tensor


def safe_divide(a: Union[Tensor, float], b: Tensor, eps: float = 1e-6):
    b = torch.clamp(b, min=eps)
    return a / b
