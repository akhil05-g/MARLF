"""Reproducibility and seeding utilities."""

import random
import numpy as np
import torch
from typing import Optional


def set_global_seed(seed: int) -> None:
    """Set random seeds for reproducibility across all libraries.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_seed_sequence(base_seed: int, n: int) -> list:
    """Generate a sequence of deterministic seeds from a base seed.

    Args:
        base_seed: The base seed.
        n: Number of seeds to generate.

    Returns:
        List of n deterministic seeds.
    """
    rng = np.random.RandomState(base_seed)
    return [int(rng.randint(0, 2**31 - 1)) for _ in range(n)]
