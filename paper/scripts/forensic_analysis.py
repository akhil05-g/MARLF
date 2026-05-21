"""Episode-by-episode deep dive: understand WHY coordination hurts.
Compare full_marlf vs no_coordination step by step.
"""
import sys, os, json
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")

root = "paper/results_final/logs"

def load(name):
    with open(os.path.join(root, name, "metrics.json")) as f:
        return json.load(f)

full = load("ablation_full_marlf_seed42")
no_coord = load("ablation_no_coordination_seed42")
no_llm = load("ablation_no_llm_seed42")
ppo = load("baseline_ppo_baseline_seed42")

print("=" * 90)
print("  EPISODE-BY-EPISODE COMPARISON: Where does each component help/hurt?")
print("=" * 90)

# Divide into 10 bins
n_eps = len(full)
bin_size = n_eps // 10

print(f"\n{'Period':<15} {'Full MARLF':>10} {'No Coord':>10} {'No LLM':>10} {'PPO':>10} {'Coord Δ':>10} {'LLM Δ':>10}")
print("-" * 85)

for i in range(10):
    start = i * bin_size
    end = (i + 1) * bin_size if i < 9 else n_eps
    
    full_r = np.mean([e["mean_reward"] for e in full[start:end]])
    nc_r = np.mean([e["mean_reward"] for e in no_coord[start:end]])
    nl_r = np.mean([e["mean_reward"] for e in no_llm[start:end]])
    ppo_r = np.mean([e["mean_reward"] for e in ppo[start:end]])
    
    coord_delta = full_r - nc_r  # Negative = coordination hurts
    llm_delta = full_r - nl_r    # Negative = LLM hurts
    
    prd = f"Ep {start}-{end}"
    print(f"  {prd:<13} {full_r:>10.3f} {nc_r:>10.3f} {nl_r:>10.3f} {ppo_r:>10.3f} {coord_delta:>+10.3f} {llm_delta:>+10.3f}")

# Deep dive into LLM score patterns
print(f"\n{'=' * 90}")
print("  LLM SCORE DISTRIBUTION ACROSS TRAINING")
print("=" * 90)

for i in range(10):
    start = i * bin_size
    end = (i + 1) * bin_size if i < 9 else n_eps
    scores = [e["llm_score"] for e in full[start:end]]
    neg_pct = sum(1 for s in scores if s < 0) / len(scores) * 100
    pos_pct = sum(1 for s in scores if s > 0) / len(scores) * 100
    zero_pct = sum(1 for s in scores if s == 0) / len(scores) * 100
    mean_s = np.mean(scores)
    alpha = np.mean([e["alpha"] for e in full[start:end]])
    
    prd = f"Ep {start}-{end}"
    print(f"  {prd:<13} mean={mean_s:>+6.3f}  neg={neg_pct:>4.0f}%  pos={pos_pct:>4.0f}%  zero={zero_pct:>4.0f}%  α={alpha:.3f}")

# Check memory penalty buildup
print(f"\n{'=' * 90}")
print("  MEMORY PENALTY BUILDUP")
print("=" * 90)

for i in range(10):
    start = i * bin_size
    end = (i + 1) * bin_size if i < 9 else n_eps
    pens = [e["memory_penalty"] for e in full[start:end]]
    mem_counts = [e.get("memory_count", 0) for e in full[start:end]]
    
    prd = f"Ep {start}-{end}"
    print(f"  {prd:<13} penalty_mean={np.mean(pens):>6.3f}  penalty_max={max(pens):>6.3f}  mem_entries={np.mean(mem_counts):.0f}")

# Check coordination biases
print(f"\n{'=' * 90}")
print("  IMPROVEMENT RATE COMPARISON (reward improvement per 100 episodes)")
print("=" * 90)

def improvement_rate(data, window=100):
    rews = [e["mean_reward"] for e in data]
    rates = []
    for i in range(window, len(rews), window):
        rate = np.mean(rews[i-window//2:i]) - np.mean(rews[i-window:i-window//2])
        rates.append(rate)
    return rates

for label, data in [("Full MARLF", full), ("No Coord", no_coord), ("No LLM", no_llm), ("PPO", ppo)]:
    rates = improvement_rate(data)
    if rates:
        early = np.mean(rates[:len(rates)//3])
        mid = np.mean(rates[len(rates)//3:2*len(rates)//3])
        late = np.mean(rates[2*len(rates)//3:])
        total = np.mean(rates)
        print(f"  {label:<15} early={early:>+6.3f}  mid={mid:>+6.3f}  late={late:>+6.3f}  total={total:>+6.3f}")

# THE SMOKING GUN: Alpha progression
print(f"\n{'=' * 90}")
print("  ALPHA TRAJECTORY (The Death Spiral)")
print("=" * 90)

alphas_full = [e["alpha"] for e in full]
alphas_nc = [e["alpha"] for e in no_coord]
betas_full = [e["beta"] for e in full]

checkpoints = [0, n_eps//4, n_eps//2, 3*n_eps//4, n_eps-1]
for cp in checkpoints:
    print(f"  Episode {cp:>5}: α={alphas_full[cp]:.4f}  β={betas_full[cp]:.4f}  "
          f"α(no_coord)={alphas_nc[cp]:.4f}")

# Damage calculation
print(f"\n{'=' * 90}")
print("  DAMAGE CALCULATION: How much reward did each component steal?")
print("=" * 90)

for name, data in [("Full MARLF", full)]:
    total_llm_damage = 0
    total_mem_damage = 0
    for e in data:
        llm_contrib = e["alpha"] * e["llm_score"]
        mem_contrib = e["beta"] * e["memory_penalty"]
        total_llm_damage += llm_contrib
        total_mem_damage += mem_contrib
    
    avg_llm = total_llm_damage / len(data)
    avg_mem = total_mem_damage / len(data)
    print(f"  LLM contribution per episode:    {avg_llm:>+8.4f} (negative = damage)")
    print(f"  Memory contribution per episode:  {-avg_mem:>+8.4f} (negative = damage)")
    print(f"  Total per-episode damage:         {avg_llm - avg_mem:>+8.4f}")
    print(f"  Total cumulative damage:          {total_llm_damage - total_mem_damage:>+8.2f} over {len(data)} episodes")
