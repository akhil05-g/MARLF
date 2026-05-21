"""MAPPO Trainer — Main orchestrator integrating all MARLF modules.

Training loop: env → collect → LLM feedback → memory → reward → update

Features:
- Checkpoint resume & auto-recovery
- Graceful shutdown (Ctrl+C saves state)
- Async LLM calls (non-blocking)
- Vectorized observation processing
- Mixed precision training (AMP)
- Comprehensive per-step logging
"""

import os
import signal
import time
import logging
import threading
import numpy as np
import torch
from pathlib import Path
from typing import Any, Dict, List, Optional

from marlf.core.networks import MultiAgentNetworkManager
from marlf.core.agent import PPOAgent
from marlf.core.buffer import RolloutBuffer
from marlf.environments.env_factory import create_env, get_env_info, get_env_type
from marlf.environments.wrappers import RewardShapingWrapper, TrajectoryRecordingWrapper, ObservationNormWrapper
from marlf.trajectory.collector import TrajectoryCollector
from marlf.llm.feedback_engine import LLMFeedbackEngine
from marlf.llm.coordinator import LLMCoordinator
from marlf.memory.episodic_memory import EpisodicMemory
from marlf.memory.pattern_detector import PatternDetector
from marlf.reward.evolution_engine import RewardEvolutionEngine
from marlf.reward.noise_filter import NoiseFilter
from marlf.reward.intrinsic_motivation import IntrinsicMotivationModule
from marlf.utils.logger import TrainingLogger
from marlf.utils.io import save_checkpoint, load_checkpoint
from marlf.utils.seed import set_global_seed

logger = logging.getLogger(__name__)


class MAPPOTrainer:
    """Full MARLF training orchestrator.

    Integrates:
    - Multi-agent PPO training
    - LLM feedback engine (Gemini)
    - Episodic memory system
    - Dynamic reward evolution
    - LLM-based coordination
    - Noise filtering
    - Checkpoint resume & crash recovery
    - Async LLM calls
    - Mixed precision training
    """

    def __init__(self, config: Dict[str, Any], experiment_name: str = "marlf"):
        self.config = config
        self.experiment_name = experiment_name
        self.device = config["project"].get("device", "cpu")
        self._shutdown_requested = False

        # Set seed
        seed = config["project"].get("seed", 42)
        set_global_seed(seed)

        # Create environment
        env_cfg = config["environment"]
        self.env = create_env(
            env_cfg["name"],
            max_cycles=env_cfg.get("max_cycles", 25),
            continuous_actions=env_cfg.get("continuous_actions", False),
        )
        self.env_info = get_env_info(self.env)
        self.env_type = get_env_type(env_cfg["name"])
        self.agent_ids = self.env_info["agent_ids"]

        # Wrap environment (order: obs_norm → recording → reward_shaping)
        self.obs_norm_wrapper = ObservationNormWrapper(self.env)
        self.recording_wrapper = TrajectoryRecordingWrapper(self.obs_norm_wrapper)
        self.reward_wrapper = RewardShapingWrapper(self.recording_wrapper)

        # Networks & agent
        # Auto-detect if parameter sharing is possible
        can_share = (
            len(set(self.env_info["obs_dims"].values())) == 1
            and len(set(self.env_info["action_dims"].values())) == 1
        )
        if not can_share:
            logger.info("Agents have different obs/action dims — disabling parameter sharing")

        self.net_manager = MultiAgentNetworkManager(
            agent_ids=self.agent_ids,
            obs_dims=self.env_info["obs_dims"],
            action_dims=self.env_info["action_dims"],
            config=config,
            device=self.device,
            parameter_sharing=can_share,
        )

        sample_net = self.net_manager.get_unique_networks()[0]
        self.agent = PPOAgent(sample_net, config["training"], self.device)

        # Optimizer
        lr = config["training"].get("lr", 3e-4)
        self.optimizer = torch.optim.Adam(
            self.net_manager.get_all_parameters(), lr=lr, eps=1e-5
        )

        # LR scheduler: warmup (5% of training) then linear decay
        self.total_timesteps = config["training"].get("total_timesteps", 1_000_000)
        n_steps = config["training"].get("n_steps", 2048)
        n_updates = max(self.total_timesteps // (n_steps * len(self.agent_ids)), 1)
        warmup_iters = max(int(n_updates * 0.05), 1)
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer, start_factor=0.1, end_factor=1.0,
            total_iters=warmup_iters,
        )
        decay_scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer, start_factor=1.0, end_factor=0.1,
            total_iters=max(n_updates - warmup_iters, 1),
        )
        self.lr_scheduler = torch.optim.lr_scheduler.SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, decay_scheduler],
            milestones=[warmup_iters],
        )

        # Buffer
        self.buffer = RolloutBuffer(
            n_steps=n_steps,
            n_agents=len(self.agent_ids),
            obs_dims=self.env_info["obs_dims"],
            agent_ids=self.agent_ids,
            gamma=config["training"].get("gamma", 0.99),
            gae_lambda=config["training"].get("gae_lambda", 0.95),
            device=self.device,
        )

        # Trajectory collector
        self.trajectory_collector = TrajectoryCollector(buffer_size=200)

        # LLM feedback engine
        self.llm_engine = LLMFeedbackEngine(config["llm"])
        self.coordinator = LLMCoordinator(self.llm_engine, config["llm"])

        # Memory system (THE NOVELTY)
        self.memory = EpisodicMemory(config["memory"])
        self.pattern_detector = PatternDetector()

        # Reward evolution engine
        self.reward_engine = RewardEvolutionEngine(config["reward"])

        # Noise filter
        self.noise_filter = NoiseFilter(config.get("noise_filter", {}))

        # Intrinsic motivation (LLM-guided dense reward)
        self.intrinsic_module = IntrinsicMotivationModule(
            config.get("intrinsic_motivation", {})
        )

        # Logger
        self.training_logger = TrainingLogger(
            log_dir=config["project"].get("log_dir", "results/logs"),
            experiment_name=experiment_name,
            config=config,
            use_tensorboard=config.get("logging", {}).get("tensorboard", True),
            use_wandb=config.get("logging", {}).get("wandb", False),
            wandb_project=config.get("logging", {}).get("wandb_project", "marlf"),
        )

        # Mixed precision (AMP)
        self.use_amp = config["training"].get("use_amp", False) and self.device == "cuda"
        self.scaler = torch.amp.GradScaler("cuda") if self.use_amp else None

        # Async LLM state
        self._async_feedback = None
        self._async_lock = threading.Lock()

        # State
        self.global_step = 0
        self.episode = 0
        self.best_reward = -float("inf")
        self._recent_rewards = []

        # Running reward normalization (Welford's algorithm)
        self._rew_mean = 0.0
        self._rew_var = 1.0
        self._rew_count = 1e-4
        self._normalize_rewards = config["training"].get("normalize_rewards", True)

        # Config shortcuts
        self.feedback_interval = config["llm"].get("feedback_interval", 50)
        self.save_interval = config.get("experiment", {}).get("save_interval", 500)
        self.auto_plot = config.get("experiment", {}).get("auto_plot", True)

        # Register signal handlers for graceful shutdown
        self._register_signal_handlers()

    def _register_signal_handlers(self):
        """Register Ctrl+C handler for graceful shutdown."""
        def _handler(signum, frame):
            if self._shutdown_requested:
                logger.warning("Force shutdown!")
                raise SystemExit(1)
            logger.info("Shutdown requested — saving checkpoint before exit...")
            self._shutdown_requested = True

        try:
            signal.signal(signal.SIGINT, _handler)
            signal.signal(signal.SIGTERM, _handler)
        except (OSError, ValueError):
            pass  # Can't set signal handlers in threads

    def resume_from_checkpoint(self, checkpoint_path: str):
        """Resume training from a saved checkpoint.

        Args:
            checkpoint_path: Path to checkpoint .pt file.
        """
        logger.info(f"Resuming from checkpoint: {checkpoint_path}")
        ckpt = load_checkpoint(checkpoint_path, self.device)

        # Restore model
        self.net_manager.load_state_dict(ckpt["policy_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])

        # Restore state
        self.global_step = ckpt.get("metrics", {}).get("global_step", 0)
        self.episode = ckpt.get("episode", 0)
        self.best_reward = ckpt.get("metrics", {}).get("best_reward", -float("inf"))

        # Restore memory
        if ckpt.get("memory_state"):
            self.memory = EpisodicMemory.deserialize(ckpt["memory_state"], self.config["memory"])

        # Restore reward engine
        if ckpt.get("reward_state"):
            self.reward_engine.load_state(ckpt["reward_state"])

        logger.info(f"Resumed at episode {self.episode}, step {self.global_step}")

    def train(self) -> Dict[str, Any]:
        """Run full training loop.

        Returns:
            Final metrics dictionary.
        """
        logger.info(f"Starting MARLF training: {self.experiment_name}")
        logger.info(f"Environment: {self.config['environment']['name']}")
        logger.info(f"Agents: {self.agent_ids}")
        logger.info(f"Total timesteps: {self.total_timesteps}")
        logger.info(f"Device: {self.device}")
        if self.use_amp:
            logger.info("Mixed precision (AMP) enabled")

        n_steps = self.config["training"].get("n_steps", 2048)
        start_time = time.time()

        try:
            while self.global_step < self.total_timesteps:
                if self._shutdown_requested:
                    logger.info("Graceful shutdown: saving final checkpoint...")
                    break

                # Collect rollout
                self._collect_rollout(n_steps)

                # PPO update (with optional AMP)
                train_metrics = self._ppo_update()

                # LR scheduler step
                if self.config["training"].get("lr_schedule") == "linear":
                    self.lr_scheduler.step()

                # Entropy annealing: linear decay to 10% of initial value
                progress = min(1.0, self.global_step / self.total_timesteps)
                base_ent = self.config["training"].get("ent_coef", 0.01)
                linear_decay = 1.0 - 0.9 * progress

                # FIX: Clean LLM-guided entropy scheduling.
                # Instead of memory-adaptive entropy (which destabilized training),
                # use a simple bounded mechanism: if LLM's last feedback said
                # "stagnating", temporarily boost entropy by 15% for the next interval.
                llm_entropy_boost = getattr(self, '_llm_entropy_boost', 1.0)
                self.agent.ent_coef = base_ent * linear_decay * llm_entropy_boost
                # Decay the boost back to 1.0 over time
                if llm_entropy_boost > 1.0:
                    self._llm_entropy_boost = max(1.0, llm_entropy_boost * 0.995)

                # Pass training progress to coordinator for bias scaling
                self.coordinator.set_training_progress(progress)
                # Store progress for intrinsic gating
                self._intrinsic_gate_progress = progress

                # Log training metrics with extra detail
                train_metrics["learning_rate"] = self.optimizer.param_groups[0]["lr"]
                train_metrics["ent_coef"] = self.agent.ent_coef
                self.training_logger.log_training_step(train_metrics)

                # Reset buffer
                self.buffer.reset()

                # Periodic checkpoint
                if self.episode > 0 and self.episode % self.save_interval == 0:
                    self._save_checkpoint()

        except Exception as e:
            logger.error(f"Training error: {e}. Saving emergency checkpoint...")
            self._save_checkpoint(suffix="_crash")
            raise

        # Flush any pending async LLM results
        self._consume_async_feedback()

        # Final save
        self._save_checkpoint()
        elapsed = time.time() - start_time
        logger.info(f"Training complete in {elapsed:.0f}s ({self.episode} episodes)")

        final_metrics = {
            "total_episodes": self.episode,
            "total_timesteps": self.global_step,
            "best_reward": self.best_reward,
            "final_alpha": self.reward_engine.alpha,
            "final_beta": self.reward_engine.beta,
            "memory_patterns": len(self.memory.entries),
            "llm_calls": self.llm_engine.get_stats()["total_calls"],
            "noise_filter_rate": self.noise_filter.get_stats()["filter_rate"],
            "training_time": elapsed,
        }

        self.training_logger.save_metrics()
        self.training_logger.close()

        # Auto-plot after training
        if self.auto_plot:
            self._run_auto_plot()

        return final_metrics

    def _ppo_update(self) -> Dict:
        """Run PPO update. Handles both shared and independent networks.

        FIX: Removed memory-confidence advantage scaling.
        Scaling advantages by memory confidence was theoretically unsound
        (no PPO justification) and corrupted gradient estimates, causing
        MARLF to underperform MAPPO. Standard advantages only.
        """

        if self.net_manager.parameter_sharing:
            # Simple case: all agents share one network
            if not self.use_amp:
                return self.agent.update(self.optimizer, self.buffer, self.config["training"])
            else:
                return self._amp_update(self.agent)
        else:
            # Heterogeneous case: per-network updates
            return self._heterogeneous_ppo_update()

    def _heterogeneous_ppo_update(self) -> Dict:
        """PPO update for agents with different obs/action dims."""
        n_epochs = self.config["training"].get("n_epochs", 10)
        batch_size = self.config["training"].get("batch_size", 64)
        normalize_adv = self.config["training"].get("normalize_advantages", True)
        metrics = {"policy_loss": [], "value_loss": [], "entropy_loss": [], "approx_kl": [], "clip_fraction": []}

        # Group agents by network
        net_groups = {}
        for aid in self.agent_ids:
            net = self.net_manager.get_network(aid)
            net_id = id(net)
            if net_id not in net_groups:
                net_groups[net_id] = {"net": net, "aids": []}
            net_groups[net_id]["aids"].append(aid)

        n = self.buffer.pos if not self.buffer.full else self.buffer.n_steps

        for net_id, group in net_groups.items():
            net = group["net"]
            aids = group["aids"]
            ppo_agent = PPOAgent(net, self.config["training"], self.device)

            # Build mini-batch for this group
            grp_obs = np.concatenate([self.buffer.observations[a][:n] for a in aids])
            grp_act = np.concatenate([self.buffer.actions[a][:n] for a in aids])
            grp_lp = np.concatenate([self.buffer.log_probs[a][:n] for a in aids])
            grp_adv = np.concatenate([self.buffer.advantages[a][:n] for a in aids])
            grp_ret = np.concatenate([self.buffer.returns[a][:n] for a in aids])
            grp_val = np.concatenate([self.buffer.values[a][:n] for a in aids])

            if normalize_adv:
                grp_adv = (grp_adv - grp_adv.mean()) / (grp_adv.std() + 1e-8)

            grp_obs = torch.tensor(grp_obs, dtype=torch.float32, device=self.device)
            grp_act = torch.tensor(grp_act, dtype=torch.long, device=self.device)
            grp_lp = torch.tensor(grp_lp, dtype=torch.float32, device=self.device)
            grp_adv = torch.tensor(grp_adv, dtype=torch.float32, device=self.device)
            grp_ret = torch.tensor(grp_ret, dtype=torch.float32, device=self.device)
            grp_val = torch.tensor(grp_val, dtype=torch.float32, device=self.device)

            total = len(grp_obs)
            for epoch in range(n_epochs):
                indices = np.arange(total)
                np.random.shuffle(indices)
                for start in range(0, total, batch_size):
                    end = min(start + batch_size, total)
                    idx = indices[start:end]
                    batch = {
                        "obs": grp_obs[idx], "actions": grp_act[idx],
                        "old_log_probs": grp_lp[idx], "advantages": grp_adv[idx],
                        "returns": grp_ret[idx], "old_values": grp_val[idx],
                    }
                    total_loss, pl, vl, el, kl, cf = ppo_agent.compute_loss(batch)
                    self.optimizer.zero_grad()
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), ppo_agent.max_grad_norm)
                    self.optimizer.step()
                    metrics["policy_loss"].append(pl)
                    metrics["value_loss"].append(vl)
                    metrics["entropy_loss"].append(el)
                    metrics["approx_kl"].append(kl)
                    metrics["clip_fraction"].append(cf)
                if np.mean(metrics["approx_kl"][-10:]) > ppo_agent.target_kl:
                    break

        return {k: float(np.mean(v)) if v else 0.0 for k, v in metrics.items()}

    def _amp_update(self, agent) -> Dict:
        """AMP-enabled PPO update."""
        n_epochs = self.config["training"].get("n_epochs", 10)
        batch_size = self.config["training"].get("batch_size", 64)
        normalize_adv = self.config["training"].get("normalize_advantages", True)
        metrics = {"policy_loss": [], "value_loss": [], "entropy_loss": [], "approx_kl": [], "clip_fraction": []}

        for epoch in range(n_epochs):
            for batch in self.buffer.get_batches(batch_size, normalize_advantages=normalize_adv):
                with torch.amp.autocast("cuda"):
                    total_loss, pl, vl, el, kl, cf = agent.compute_loss(batch)
                self.optimizer.zero_grad()
                self.scaler.scale(total_loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(agent.network.parameters(), agent.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                metrics["policy_loss"].append(pl)
                metrics["value_loss"].append(vl)
                metrics["entropy_loss"].append(el)
                metrics["approx_kl"].append(kl)
                metrics["clip_fraction"].append(cf)
            if np.mean(metrics["approx_kl"][-10:]) > agent.target_kl:
                break

        return {k: float(np.mean(v)) for k, v in metrics.items()}

    def _collect_rollout(self, n_steps: int):
        """Collect n_steps of experience from environment.

        Optimized with batched forward pass — all agents processed in a
        single network call when parameter sharing is enabled.
        """
        obs, infos = self.reward_wrapper.reset()
        episode_rewards = {aid: 0.0 for aid in self.agent_ids}
        use_shared = self.net_manager.parameter_sharing
        shared_net = self.net_manager.get_unique_networks()[0] if use_shared else None

        # Pre-cache LLM scores to avoid repeated property lookups
        _llm_score = self.reward_engine.current_llm_score
        _mem_penalty = self.reward_engine.current_memory_penalty

        for step in range(n_steps):
            active_ids = [aid for aid in self.agent_ids if aid in obs]

            if use_shared and len(active_ids) > 1:
                # ── BATCHED forward pass: stack all agents, single call ──
                obs_list = [np.array(obs[aid], dtype=np.float32) for aid in active_ids]
                obs_batch = torch.tensor(np.stack(obs_list), device=self.device)

                # Stack action biases if any
                bias_batch = None
                biases = [self.coordinator.get_action_bias(aid) for aid in active_ids]
                if any(b is not None for b in biases):
                    bias_list = [b if b is not None else np.zeros_like(obs_list[0][:self.env_info['action_dims'][active_ids[0]]]) for b in biases]
                    bias_batch = torch.tensor(np.stack(bias_list), device=self.device)

                with torch.no_grad():
                    acts, lps, ents, vals = shared_net.get_action_and_value(
                        obs_batch, action_bias=bias_batch
                    )

                actions = {aid: acts[i].item() for i, aid in enumerate(active_ids)}
                log_probs = {aid: lps[i].item() for i, aid in enumerate(active_ids)}
                values = {aid: vals[i].item() for i, aid in enumerate(active_ids)}
            else:
                # ── Sequential fallback (no parameter sharing) ──
                actions, log_probs, values = {}, {}, {}
                for aid in active_ids:
                    network = self.net_manager.get_network(aid)
                    obs_t = torch.tensor(np.array(obs[aid], dtype=np.float32),
                                         device=self.device).unsqueeze(0)
                    bias = self.coordinator.get_action_bias(aid)
                    bias_t = torch.tensor(bias, device=self.device).unsqueeze(0) if bias is not None else None
                    with torch.no_grad():
                        act, lp, ent, val = network.get_action_and_value(obs_t, action_bias=bias_t)
                    actions[aid] = act.item()
                    log_probs[aid] = lp.item()
                    values[aid] = val.item()

            # Environment step
            next_obs, rewards, terminations, truncations, infos = self.reward_wrapper.step(actions)

            # Apply shaped rewards (vectorized) with running normalization
            shaped_rewards = {}

            # FIX: Gate intrinsic bonuses — only active after 50% training
            # progress, ramped in gradually. This prevents noisy per-step
            # bonuses from corrupting the reward signal during learning.
            intrinsic_bonuses = {aid: 0.0 for aid in active_ids}
            intrinsic_gate = max(0.0, (progress - 0.5) * 2.0) if hasattr(self, '_intrinsic_gate_progress') else 0.0
            if intrinsic_gate > 0.01 and self.intrinsic_module.enabled:
                raw_bonuses = self.intrinsic_module.compute_bonus(
                    observations=obs, actions=actions, agent_ids=active_ids
                )
                intrinsic_bonuses = {aid: raw_bonuses.get(aid, 0.0) * intrinsic_gate
                                     for aid in active_ids}

            for aid in active_ids:
                if aid in rewards:
                    base_reward = rewards[aid]

                    # Compute shaped reward (includes env + positive LLM bonus)
                    shaped = self.reward_engine.compute_shaped_reward(
                        env_reward=base_reward,
                        llm_score=_llm_score,
                        memory_penalty=_mem_penalty,
                        agent_id=aid,
                    )
                    # Add gated intrinsic motivation bonus
                    shaped += intrinsic_bonuses.get(aid, 0.0)

                    # FIX: Normalize the FULL shaped reward together.
                    # Previously only env reward was normalized, leaving
                    # LLM bonuses unnormalized — causing outsized influence.
                    if self._normalize_rewards:
                        self._rew_count += 1
                        delta = shaped - self._rew_mean
                        self._rew_mean += delta / self._rew_count
                        delta2 = shaped - self._rew_mean
                        self._rew_var += (delta * delta2 - self._rew_var) / self._rew_count
                        std = max(self._rew_var ** 0.5, 1e-6)
                        shaped = shaped / std

                    shaped_rewards[aid] = shaped
                    episode_rewards[aid] = episode_rewards.get(aid, 0) + rewards[aid]

            # Store in buffer
            dones = {aid: terminations.get(aid, False) or truncations.get(aid, False)
                     for aid in self.agent_ids}

            self.buffer.add_batch(
                observations={aid: np.array(obs[aid], dtype=np.float32) for aid in obs},
                actions=actions,
                rewards=shaped_rewards,
                dones=dones,
                log_probs=log_probs,
                values=values,
            )

            self.global_step += len(active_ids)

            # Check if episode ended
            all_done = all(dones.get(aid, True) for aid in self.agent_ids)
            if all_done:
                self._on_episode_end(episode_rewards)
                # Refresh cached scores after LLM feedback
                _llm_score = self.reward_engine.current_llm_score
                _mem_penalty = self.reward_engine.current_memory_penalty
                if self._shutdown_requested:
                    break
                obs, infos = self.reward_wrapper.reset()
                episode_rewards = {aid: 0.0 for aid in self.agent_ids}
            else:
                obs = next_obs

        # Compute GAE with bootstrap values (batched)
        active_boot = [aid for aid in self.agent_ids if aid in obs]
        if use_shared and len(active_boot) > 1:
            obs_stack = torch.tensor(
                np.stack([np.array(obs[aid], dtype=np.float32) for aid in active_boot]),
                device=self.device
            )
            with torch.no_grad():
                boot_vals = shared_net.get_value(obs_stack)
            last_values = {aid: boot_vals[i].item() for i, aid in enumerate(active_boot)}
            last_dones = {aid: False for aid in active_boot}
        else:
            last_values, last_dones = {}, {}
            for aid in self.agent_ids:
                if aid in obs:
                    network = self.net_manager.get_network(aid)
                    with torch.no_grad():
                        obs_t = torch.tensor(np.array(obs[aid], dtype=np.float32),
                                            device=self.device).unsqueeze(0)
                        last_values[aid] = network.get_value(obs_t).item()
                    last_dones[aid] = False
                else:
                    last_values[aid] = 0.0
                    last_dones[aid] = True

        # Fill missing agents
        for aid in self.agent_ids:
            if aid not in last_values:
                last_values[aid] = 0.0
                last_dones[aid] = True

        self.buffer.compute_gae(last_values, last_dones)

    def _on_episode_end(self, episode_rewards: Dict[str, float]):
        """Handle end-of-episode logic: logging, LLM feedback, memory update."""
        self.episode += 1
        mean_reward = np.mean(list(episode_rewards.values()))
        self._recent_rewards.append(mean_reward)

        # Update best reward
        if mean_reward > self.best_reward:
            self.best_reward = mean_reward

        # Record trajectory
        traj_data = self.recording_wrapper.get_episode_trajectory()
        traj_metrics = self.recording_wrapper.compute_episode_metrics()
        self.trajectory_collector.record_episode(traj_data, traj_metrics)

        # === ALWAYS update reward engine (detects warmup → active transition) ===
        # This MUST happen every episode — otherwise the engine can never
        # activate because update() was previously only called inside the
        # LLM feedback path, which was skipped during warmup (chicken-and-egg).
        memory_penalty = self.memory.compute_penalty()
        self.reward_engine.update(
            episode=self.episode,
            llm_score=self.reward_engine.current_llm_score,
            memory_penalty=memory_penalty,
            memory_confidence=0.5,
            recent_reward=mean_reward,
        )

        # === Comprehensive per-episode logging ===
        episode_log = {
            "mean_reward": mean_reward,
            "total_team_reward": sum(episode_rewards.values()),
            "alpha": self.reward_engine.alpha,
            "beta": self.reward_engine.beta,
            "memory_count": len(self.memory.entries),
            "llm_score": self.reward_engine.current_llm_score,
            "memory_penalty": self.reward_engine.current_memory_penalty,
            "best_reward": self.best_reward,
            "is_warmup": not self.reward_engine.is_active,
            **{f"reward_{aid}": r for aid, r in episode_rewards.items()},
        }
        self.training_logger.log_episode(episode_log)

        # === Skip LLM during warmup — let PPO establish baseline ===
        if not self.reward_engine.is_active:
            # Pure PPO warmup — no LLM interference
            if self.episode % 100 == 0:
                logger.info(f"Warmup phase: episode {self.episode}/{self.reward_engine.warmup_episodes} "
                            f"(mean_reward={mean_reward:.3f})")
            # Still log reward weights during warmup for tracking
            self.training_logger.log_reward_weights(
                self.reward_engine.alpha, self.reward_engine.beta, self.episode
            )
            return

        # === LLM Feedback (periodic, only after warmup) ===
        if self.episode % self.feedback_interval == 0:
            self._run_llm_feedback()

        # === Coordination update (periodic, only after warmup) ===
        if self.coordinator.should_coordinate(self.episode):
            self._run_coordination()

        # Decay coordination biases
        self.coordinator.decay_biases()

        # Log reward weights
        self.training_logger.log_reward_weights(
            self.reward_engine.alpha, self.reward_engine.beta, self.episode
        )

    def _run_llm_feedback(self):
        """Query LLM for feedback asynchronously (non-blocking).

        The LLM call runs in a background thread.  Training continues
        immediately.  Results are consumed on the *next* feedback tick.
        """
        # ── 1. Consume any pending async result first ──
        self._consume_async_feedback()

        # ── 2. Kick off a new async call ──
        summary = self.trajectory_collector.generate_summary(
            n_episodes=5, env_type=self.env_type
        )
        memory_context = self.memory.get_memory_context()
        episode_snapshot = self.episode
        do_analysis = (self.episode % (self.feedback_interval * 5) == 0)

        def _bg_task():
            try:
                feedback = self.llm_engine.get_feedback(
                    trajectory_summary=summary,
                    env_type=self.env_type,
                    memory_context=memory_context,
                )
                analysis = None
                if do_analysis:
                    analysis = self.llm_engine.get_reward_analysis(
                        episode_summaries=summary,
                        memory_patterns=memory_context,
                    )
                with self._async_lock:
                    self._async_feedback = {
                        "feedback": feedback,
                        "analysis": analysis,
                        "episode": episode_snapshot,
                        "summary": summary,
                    }
            except Exception as e:
                logger.warning(f"Async LLM feedback failed: {e}")

        t = threading.Thread(target=_bg_task, daemon=True)
        t.start()

    def _consume_async_feedback(self):
        """Apply pending async LLM results (called at next feedback tick)."""
        with self._async_lock:
            pending = self._async_feedback
            self._async_feedback = None

        if pending is None:
            return

        try:
            feedback = pending["feedback"]
            ep = pending["episode"]

            # Filter noise
            traj_stats = self.trajectory_collector.get_statistics()
            feedback = self.noise_filter.filter_feedback(feedback, traj_stats)

            # Parse feedback for intrinsic motivation directives
            self.intrinsic_module.parse_llm_feedback(feedback)

            # FIX: LLM-guided entropy scheduling (clean, bounded)
            # If LLM detects stagnation, temporarily boost entropy
            score = feedback.get("score", 0.0)
            if score < -0.3:
                self._llm_entropy_boost = 1.15  # 15% boost, decays via 0.995
            elif score > 0.3:
                self._llm_entropy_boost = 1.0   # Good progress, normal entropy

            # Store in memory
            self.memory.store_feedback(feedback, ep)

            # Update reward engine
            memory_penalty = self.memory.compute_penalty()
            memory_stats = self.memory.get_statistics()
            recent_rw = self._recent_rewards[-1] if self._recent_rewards else None
            self.reward_engine.update(
                episode=ep,
                llm_score=feedback.get("score", 0.0),
                memory_penalty=memory_penalty,
                memory_confidence=feedback.get("confidence", 0.5),
                recent_reward=recent_rw,
            )

            # Log
            self.training_logger.log_llm_feedback(feedback, ep)
            self.training_logger.log_memory_state(memory_stats, ep)

            # Apply reward weight analysis if present
            analysis = pending.get("analysis")
            if analysis:
                self.reward_engine.apply_llm_adjustment(
                    alpha_mult=analysis.get("alpha_adjustment", 1.0),
                    beta_mult=analysis.get("beta_adjustment", 1.0),
                )

        except Exception as e:
            logger.warning(f"Failed to consume async feedback: {e}")

    def _run_coordination(self):
        """Query LLM for coordination updates."""
        try:
            summary = self.trajectory_collector.generate_summary(n_episodes=5, env_type=self.env_type)
            sample_action_dim = list(self.env_info["action_dims"].values())[0]

            self.coordinator.update_coordination(
                trajectory_summary=summary,
                agent_ids=self.agent_ids,
                env_type=self.env_type,
                action_space_size=sample_action_dim,
                episode=self.episode,
            )
        except Exception as e:
            logger.warning(f"Coordination update failed: {e}")

    def _save_checkpoint(self, suffix=""):
        """Save training checkpoint (deduplicated — single serialize)."""
        ckpt_dir = self.config["project"].get("checkpoint_dir", "results/checkpoints")
        base_dir = Path(ckpt_dir) / self.experiment_name
        path = base_dir / f"checkpoint_ep{self.episode}{suffix}.pt"

        # Serialize once, reuse for both saves
        ckpt_data = dict(
            policy_state=self.net_manager.state_dict(),
            optimizer_state=self.optimizer.state_dict(),
            config=self.config,
            episode=self.episode,
            metrics={"best_reward": self.best_reward, "global_step": self.global_step},
            memory_state=self.memory.serialize(),
            reward_state=self.reward_engine.get_state(),
        )

        save_checkpoint(path=str(path), **ckpt_data)

        # Symlink-style: save latest.pt by reusing same data
        latest_path = base_dir / "latest.pt"
        save_checkpoint(path=str(latest_path), **ckpt_data)

        logger.info(f"Checkpoint saved: episode {self.episode}")

    def _run_auto_plot(self):
        """Auto-generate plots after training."""
        try:
            from scripts.auto_plot import auto_plot
            log_dir = Path(self.config["project"].get("log_dir", "results/logs")) / self.experiment_name
            auto_plot([str(log_dir)])
        except Exception as e:
            logger.warning(f"Auto-plot failed: {e}")

    def get_memory(self) -> EpisodicMemory:
        """Get the memory module (for cross-env transfer)."""
        return self.memory

    def set_memory(self, memory: EpisodicMemory):
        """Set the memory module (for cross-env transfer)."""
        self.memory = memory
