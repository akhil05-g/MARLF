<div align="center">

# MARLF
### Memory-Augmented Reinforcement Learning with LLM Feedback

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Gemini](https://img.shields.io/badge/Google_Gemini-API-4285F4?style=flat-square&logo=google&logoColor=white)](https://ai.google.dev)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

*A novel closed-loop framework where LLM behavioral feedback is stored in persistent episodic memory that both contextualizes future LLM queries and generates penalty signals for dynamic reward shaping in multi-agent RL.*

[Paper PDF](paper/) · [Architecture](#-architecture) · [Quick Start](#-quick-start) · [Why This Exists](#-why-this-exists)

</div>

---

## 🎯 Why This Exists

In standard Multi-Agent RL, you define a reward function once and hope it works. But:

| Problem | What Goes Wrong |
|---------|----------------|
| **Reward engineering is hard** | Hand-designing rewards for multi-agent coordination is tedious and brittle |
| **Static rewards can't adapt** | A fixed reward function can't guide agents through different training phases |
| **No behavioral coaching** | Agents learn *what* to optimize but not *how* to coordinate |
| **LLMs are stateless** | Existing LLM-for-RL approaches (Eureka, RLAIF) forget everything between calls |

**MARLF solves this** by introducing a *coach with memory*. An LLM (Gemini) watches the agents, identifies behavioral patterns, and adjusts rewards dynamically — while remembering what it said before. The memory ensures the coach doesn't repeat advice and that persistent mistakes get penalized harder over time.

> **Core insight**: The LLM has memory → memory shapes the reward → reward shapes the policy → policy changes what the LLM sees → cycle repeats. This closed-loop architecture with persistent memory does not exist in any published work.

---

## 🧠 Key Contributions

| # | Innovation | Novelty | Description |
|---|-----------|---------|-------------|
| 1 | **Closed-Loop LLM Memory** | 🟢 Strong | Feedback stored in episodic memory → injected as context in next LLM call → AND used as penalty in reward. No paper does both simultaneously. |
| 2 | **Dynamic Reward Evolution** | 🟡 Moderate | `R = R_env + α·LLM - β·Memory` where α decays (LLM matters less) and β grows (penalties escalate). Phase-aware + LLM-adjustable. |
| 3 | **Multi-Agent LLM Coordination** | 🟡 Moderate | LLM generates role assignments → converted to soft action biases → biases decay so learned policy takes over. |
| 4 | **Noise-Robust Feedback** | ⚪ Engineering | Three-layer filter (z-score, trajectory consistency, historical agreement) to handle LLM hallucination. |
| 5 | **Cross-Environment Transfer** | 🟡 Moderate | Memory patterns generalize from one environment to another with confidence discounting. |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    TRAINING LOOP (trainer.py)                    │
│                                                                 │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐  │
│  │ Environment   │───→│ Trajectory   │───→│ LLM Feedback     │  │
│  │ (PettingZoo)  │    │ Collector    │    │ Engine (Gemini)  │  │
│  └──────┬───────┘    └──────────────┘    └────────┬─────────┘  │
│         │                                          │            │
│         │            ┌──────────────┐              │            │
│         │            │ Noise Filter │←─────────────┘            │
│         │            └──────┬───────┘                           │
│         │                   │                                   │
│         │            ┌──────▼───────┐    ┌──────────────────┐  │
│         │            │ Episodic     │───→│ Reward Evolution  │  │
│         │            │ Memory       │    │ Engine            │  │
│         │            └──────────────┘    └────────┬─────────┘  │
│         │                                          │            │
│         │  shaped_reward = env + α·LLM - β·memory  │            │
│         │←─────────────────────────────────────────┘            │
│         │                                                       │
│  ┌──────▼───────┐    ┌──────────────┐                          │
│  │ PPO Agent     │───→│ Policy Update│                          │
│  │ (Actor-Critic)│    │ (Gradient)   │                          │
│  └──────────────┘    └──────────────┘                          │
└─────────────────────────────────────────────────────────────────┘
```

### The Feedback Loop in Action

```
Episode 50    → Gemini: "agents colliding frequently" (score: -0.6)
                Memory stores: {collision, severity: 0.8, freq: 1}
                Reward: R_env + 0.3×(-0.6) = R_env - 0.18

Episode 100   → Gemini sees memory context → "collision still happening"
                Memory: {collision, freq: 2, trend: stable}, β grows
                Penalty kicks in → agents learn faster

Episode 200   → Agents learned to avoid collision
                Memory: {collision, trend: decreasing, decay: 0.6}
                Penalty reduces, α decayed → less LLM influence needed

Episode 500   → Policy is strong, α ≈ 0.08, β ≈ 0.45
                Agents coordinate without LLM guidance
```

---

## 📁 Project Structure

```
MARLF/
├── marlf/                      # Core Framework
│   ├── core/                   # PPO agent, Actor-Critic networks, rollout buffer, trainer
│   ├── environments/           # PettingZoo factory + reward shaping wrappers
│   ├── trajectory/             # Episode collection + natural language summaries
│   ├── llm/                    # Gemini feedback engine + coordination + prompts
│   ├── memory/                 # Episodic memory (★ NOVEL) + pattern detection + transfer
│   ├── reward/                 # Dynamic reward evolution + noise filter + adaptive weights
│   └── utils/                  # Config, logging, dashboard, checkpoints, seeding
├── config/                     # YAML hyperparameters + experiment overrides
├── scripts/                    # train.py, evaluate.py entry points
├── tests/                      # Unit + integration tests
├── dashboard/                  # Live training dashboard (HTML/CSS/JS)
├── paper/                      # Paper PDF, experiments, visualization scripts
├── requirements.txt
└── setup.py
```

---

## ⚡ Quick Start

### 1. Install
```bash
git clone https://github.com/akhil05-g/MARLF.git
cd MARLF
pip install -r requirements.txt
```

### 2. Set API Key
```bash
# Get key at https://aistudio.google.com/apikey
export GOOGLE_API_KEY="your-gemini-api-key"
```

### 3. Train
```bash
# Default: simple_spread_v3, 1M timesteps
python scripts/train.py

# Custom environment + seed
python scripts/train.py --env simple_tag_v3 --timesteps 500000 --seed 42

# Quick test (5 minutes)
python scripts/train.py --timesteps 50000 --name quick_test
```

### 4. Evaluate
```bash
python scripts/evaluate.py --checkpoint results/checkpoints/marlf/checkpoint_ep500.pt --episodes 50
```

### 5. Live Dashboard
```bash
python -c "from marlf.utils.dashboard import start_dashboard; start_dashboard()"
# Open http://localhost:8050
```

### 6. Run Tests
```bash
python -m pytest tests/ -v
```

---

## ⚙️ Tech Stack

| Layer | Technologies |
|-------|-------------|
| **RL Engine** | PyTorch, PPO (MAPPO), GAE, Actor-Critic |
| **Multi-Agent** | PettingZoo (MPE), SuperSuit |
| **LLM Integration** | Google Gemini (Vertex AI), Structured JSON output |
| **Memory** | Custom episodic memory with decay, merging, trend detection |
| **Dashboard** | FastAPI + WebSockets, live training monitor |
| **Logging** | TensorBoard, Weights & Biases |
| **Visualization** | Matplotlib, Seaborn (publication-quality plots) |

---

## 📊 Environments

| Environment | Type | Task | Agents |
|------------|------|------|--------|
| `simple_spread_v3` | Cooperative | Cover all landmarks | 3 |
| `simple_tag_v3` | Competitive | Predators catch prey | 4 |
| `simple_reference_v3` | Cooperative + Comm | Navigate via communication | 2 |

---

## 📚 Related Work

| Paper | Relationship to MARLF |
|-------|----------------------|
| **Eureka** (Ma et al., ICLR 2024) | LLM designs reward code — but stateless, no memory |
| **MAPPO** (Yu et al., NeurIPS 2022) | Our RL backbone — we extend with LLM feedback |
| **MemRL** (2024) | Episodic memory for LLM agents — but for task-solving, not reward shaping |
| **Constitutional AI** (Anthropic, 2023) | AI feedback for alignment — we extend to RL training loop |

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">
<b>MARLF</b> — Teaching RL agents with an LLM coach that remembers.
</div>
