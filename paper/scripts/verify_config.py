"""Verify config loads correctly with all optimizations."""
import sys
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding="utf-8")
import json
from marlf.utils.config import load_config

c = load_config(None)
print("Reward config:")
print(json.dumps(c.get("reward", {}), indent=2))
print("\nNetwork config:")
print(json.dumps(c.get("network", {}), indent=2))
print("\nTraining config (key parts):")
t = c.get("training", {})
print(f"  lr: {t.get('lr')}")
print(f"  ent_coef: {t.get('ent_coef')}")
print(f"  total_timesteps: {t.get('total_timesteps')}")
