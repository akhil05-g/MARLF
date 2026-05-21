"""Save/load utilities for checkpoints and data."""

import json
import pickle
import torch
import numpy as np
from pathlib import Path
from typing import Any, Dict, Optional
from datetime import datetime


def save_checkpoint(
    path: str,
    policy_state: Dict,
    optimizer_state: Dict,
    config: Dict,
    episode: int,
    metrics: Optional[Dict] = None,
    memory_state: Optional[Dict] = None,
    reward_state: Optional[Dict] = None,
):
    """Save a full training checkpoint.

    Args:
        path: File path for the checkpoint.
        policy_state: Policy network state dict.
        optimizer_state: Optimizer state dict.
        config: Training configuration.
        episode: Current episode number.
        metrics: Optional metrics dict.
        memory_state: Optional memory module state.
        reward_state: Optional reward engine state.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "policy_state": policy_state,
        "optimizer_state": optimizer_state,
        "config": config,
        "episode": episode,
        "timestamp": datetime.now().isoformat(),
        "metrics": metrics or {},
        "memory_state": memory_state,
        "reward_state": reward_state,
    }
    torch.save(checkpoint, path)


def load_checkpoint(path: str, device: str = "cpu") -> Dict:
    """Load a training checkpoint.

    Args:
        path: File path of the checkpoint.
        device: Device to map tensors to.

    Returns:
        Checkpoint dictionary.
    """
    return torch.load(path, map_location=device, weights_only=False)


def save_results(path: str, results: Dict[str, Any]):
    """Save experiment results to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Convert numpy arrays to lists for JSON serialization
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        return obj

    serializable = json.loads(json.dumps(results, default=convert))
    with open(path, "w") as f:
        json.dump(serializable, f, indent=2)


def load_results(path: str) -> Dict[str, Any]:
    """Load experiment results from JSON."""
    with open(path, "r") as f:
        return json.load(f)


def save_memory(path: str, memory_data: Any):
    """Save memory module state to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(memory_data, f)


def load_memory(path: str) -> Any:
    """Load memory module state from disk."""
    with open(path, "rb") as f:
        return pickle.load(f)
