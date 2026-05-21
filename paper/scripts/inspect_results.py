"""Inspect raw experiment results to understand data structure."""
import json
import os

base = "paper/results_final/raw_data"

# Main results
print("=" * 60)
print("MAIN RESULTS")
print("=" * 60)
with open(os.path.join(base, "main_results.json")) as f:
    main = json.load(f)

for exp_name, data in main.items():
    print(f"\n--- {exp_name} ---")
    print(f"  final_reward: {data['final_reward']}")
    print(f"  best_reward:  {data['best_reward']}")
    print(f"  convergence:  {data['convergence_speed']}")
    print(f"  stability:    {data['stability']}")
    print(f"  sample_eff:   {data['sample_efficiency']}")
    print(f"  seeds:        {data['seeds']}")

# Baseline results
print("\n" + "=" * 60)
print("BASELINE RESULTS")
print("=" * 60)
with open(os.path.join(base, "baseline_results.json")) as f:
    baselines = json.load(f)

for exp_name, data in baselines.items():
    if isinstance(data, dict):
        print(f"\n--- {exp_name} ---")
        for k, v in data.items():
            if k != "individual_results":
                print(f"  {k}: {v}")

# Transfer results
print("\n" + "=" * 60)
print("TRANSFER RESULTS")
print("=" * 60)
with open(os.path.join(base, "transfer_results.json")) as f:
    transfer = json.load(f)
print(json.dumps(transfer, indent=2))

# All results summary
print("\n" + "=" * 60)
print("ALL_RESULTS.JSON TOP-LEVEL KEYS")
print("=" * 60)
with open("paper/results_final/all_results.json") as f:
    all_res = json.load(f)
print(list(all_res.keys()))
for k, v in all_res.items():
    if isinstance(v, dict):
        print(f"  {k}: {list(v.keys())[:5]}...")
    else:
        print(f"  {k}: {type(v).__name__}")
