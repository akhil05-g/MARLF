"""MARLF Interactive Demo Server — Multi-Environment Support.

Loads trained agents for ALL environments and runs live simulation.
Each dashboard (/app, /tag, /reference) uses its own trained model.

Usage:
    python demo/server.py
    python demo/server.py --port 8060
"""

import os
import sys
import json
import time
import asyncio
import logging
import argparse
import numpy as np
import torch
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add project root
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
import uvicorn

from marlf.core.networks import MultiAgentNetworkManager
from marlf.environments.env_factory import create_env, get_env_info, ENV_REGISTRY
from marlf.utils.io import load_checkpoint

logger = logging.getLogger(__name__)

app = FastAPI(title="MARLF Interactive Demo")

# ── Environment → experiment name mapping ─────────────────────────────
ENV_EXPERIMENT_MAP = {
    "simple_spread_v3": "marlf_spread",
    "simple_tag_v3": "marlf_tag",
    "simple_reference_v3": "marlf_reference",
}

# ── Per-environment state (each env gets its own model + data) ────────
ENV_STATES: Dict[str, Dict] = {}

# Active env for legacy endpoints
ACTIVE_ENV = "simple_spread_v3"


def auto_detect_sharing(env_info: Dict) -> bool:
    """Detect if parameter sharing is safe for this environment."""
    return (
        len(set(env_info["obs_dims"].values())) == 1
        and len(set(env_info["action_dims"].values())) == 1
    )


def find_checkpoint_for_env(env_name: str) -> Optional[str]:
    """Find the best checkpoint for a given environment."""
    ckpt_root = PROJECT_ROOT / "results" / "checkpoints"
    if not ckpt_root.exists():
        return None

    # Try experiment-mapped name first
    exp_name = ENV_EXPERIMENT_MAP.get(env_name)
    if exp_name:
        latest = ckpt_root / exp_name / "latest.pt"
        if latest.exists():
            return str(latest)

    # Fallback: scan all checkpoint dirs
    for d in sorted(ckpt_root.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        latest = d / "latest.pt"
        if latest.exists():
            try:
                ckpt = load_checkpoint(str(latest), device="cpu")
                if ckpt["config"]["environment"]["name"] == env_name:
                    return str(latest)
            except Exception:
                continue
    return None


def load_metrics_for_env(env_name: str) -> List[Dict]:
    """Load training metrics for a specific environment."""
    exp_name = ENV_EXPERIMENT_MAP.get(env_name, "")
    log_dir = PROJECT_ROOT / "results" / "logs" / exp_name
    mf = log_dir / "metrics.json"
    if mf.exists():
        with open(mf) as f:
            return json.load(f)

    # Fallback: scan all log dirs
    log_root = PROJECT_ROOT / "results" / "logs"
    if log_root.exists():
        for d in sorted(log_root.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            cfg_file = d / "config.json"
            if cfg_file.exists():
                with open(cfg_file) as f:
                    cfg = json.load(f)
                if cfg.get("environment", {}).get("name") == env_name:
                    mf = d / "metrics.json"
                    if mf.exists():
                        with open(mf) as f:
                            return json.load(f)
    return []


def load_env_state(env_name: str) -> Dict:
    """Load or create state for a specific environment."""
    if env_name in ENV_STATES and ENV_STATES[env_name].get("is_loaded"):
        return ENV_STATES[env_name]

    state = {
        "env_name": env_name,
        "config": None,
        "net_manager": None,
        "env": None,
        "env_info": None,
        "agent_ids": [],
        "metrics": [],
        "memory_state": None,
        "reward_state": None,
        "episode": 0,
        "best_reward": 0,
        "has_trained_model": False,
        "is_loaded": False,
    }

    # Create environment
    try:
        env = create_env(env_name, max_cycles=25, continuous_actions=False)
        env_info = get_env_info(env)
        state["env"] = env
        state["env_info"] = env_info
        state["agent_ids"] = env_info["agent_ids"]
    except Exception as e:
        logger.error(f"Failed to create env {env_name}: {e}")
        ENV_STATES[env_name] = state
        return state

    # Find and load checkpoint
    ckpt_path = find_checkpoint_for_env(env_name)
    if ckpt_path:
        try:
            ckpt = load_checkpoint(ckpt_path, device="cpu")
            config = ckpt["config"]
            can_share = auto_detect_sharing(env_info)

            net_manager = MultiAgentNetworkManager(
                agent_ids=env_info["agent_ids"],
                obs_dims=env_info["obs_dims"],
                action_dims=env_info["action_dims"],
                config=config,
                device="cpu",
                parameter_sharing=can_share,
            )
            net_manager.load_state_dict(ckpt["policy_state"])
            for net in net_manager.get_unique_networks():
                net.eval()

            state["config"] = config
            state["net_manager"] = net_manager
            state["memory_state"] = ckpt.get("memory_state")
            state["reward_state"] = ckpt.get("reward_state")
            state["episode"] = ckpt.get("episode", 0)
            state["best_reward"] = ckpt.get("metrics", {}).get("best_reward", 0)
            state["has_trained_model"] = True
            state["checkpoint_path"] = ckpt_path
            logger.info(f"  ✓ {env_name}: loaded {ckpt_path} (ep {state['episode']})")
        except Exception as e:
            logger.warning(f"  ✗ {env_name}: checkpoint load failed: {e}")

    # Load metrics
    state["metrics"] = load_metrics_for_env(env_name)
    state["is_loaded"] = True

    ENV_STATES[env_name] = state
    return state


def run_episode_for_env(env_name: str, max_steps=50):
    """Run one episode for a specific environment."""
    state = load_env_state(env_name)
    env = state["env"]
    net_manager = state.get("net_manager")
    agent_ids = state["agent_ids"]
    use_random = net_manager is None

    obs, _ = env.reset()
    frames = []
    total_rewards = {aid: 0.0 for aid in agent_ids}
    ACTION_NAMES = ['No-op', 'Move Left', 'Move Right', 'Move Down', 'Move Up']

    for step in range(max_steps):
        positions = {}
        landmarks = {}
        agent_details = {}

        # Get entity positions from env.unwrapped
        try:
            world = env.unwrapped.world
            for i, agent in enumerate(world.agents):
                aid = agent_ids[i] if i < len(agent_ids) else f'agent_{i}'
                positions[aid] = {
                    "x": float(agent.state.p_pos[0]),
                    "y": float(agent.state.p_pos[1]),
                    "vx": float(agent.state.p_vel[0]),
                    "vy": float(agent.state.p_vel[1]),
                }
                agent_details[aid] = {
                    "name": agent.name,
                    "size": float(agent.size),
                    "max_speed": float(getattr(agent, 'max_speed', 0)),
                    "collide": getattr(agent, 'collide', False),
                    "adversary": getattr(agent, 'adversary', False),
                }
            for i, lm in enumerate(world.landmarks):
                landmarks[f"landmark_{i}"] = {
                    "x": float(lm.state.p_pos[0]),
                    "y": float(lm.state.p_pos[1]),
                    "name": getattr(lm, 'name', f'landmark_{i}'),
                    "size": float(lm.size),
                }
        except Exception:
            for aid in agent_ids:
                if aid in obs:
                    o = np.array(obs[aid])
                    positions[aid] = {"x": float(o[2]), "y": float(o[3]),
                                      "vx": float(o[0]), "vy": float(o[1])}

        # Get actions
        actions = {}
        action_probs = {}
        values = {}
        for aid in agent_ids:
            if aid not in obs:
                continue
            if use_random:
                act_space = env.action_space(aid)
                actions[aid] = int(act_space.sample())
                action_probs[aid] = [1.0 / act_space.n] * act_space.n
                values[aid] = 0.0
            else:
                net = net_manager.get_network(aid)
                obs_t = torch.tensor(np.array(obs[aid], dtype=np.float32)).unsqueeze(0)
                with torch.no_grad():
                    act, lp, ent, val = net.get_action_and_value(obs_t)
                    probs = net.get_action_probs(obs_t)
                actions[aid] = act.item()
                action_probs[aid] = probs.squeeze().tolist()
                values[aid] = float(val.item())

        next_obs, rewards, terms, truncs, infos = env.step(actions)

        for aid in agent_ids:
            total_rewards[aid] = total_rewards.get(aid, 0) + rewards.get(aid, 0)

        frame = {
            "step": step,
            "positions": positions,
            "landmarks": landmarks,
            "agent_details": agent_details,
            "actions": {a: {"id": v, "name": ACTION_NAMES[v] if v < len(ACTION_NAMES) else str(v)}
                        for a, v in actions.items()},
            "action_probs": action_probs,
            "values": values,
            "rewards": {a: float(r) for a, r in rewards.items()},
            "total_rewards": {a: float(r) for a, r in total_rewards.items()},
        }
        frames.append(frame)

        if all(terms.get(a, False) or truncs.get(a, False) for a in agent_ids):
            break

        obs = next_obs

    return frames


def get_env_for_route(route: str) -> str:
    """Map dashboard route to environment name."""
    route_map = {
        "app": "simple_spread_v3",
        "spread": "simple_spread_v3",
        "tag": "simple_tag_v3",
        "reference": "simple_reference_v3",
    }
    return route_map.get(route, "simple_spread_v3")


# ── Page Routes ──────────────────────────────────────────────────────────

@app.get("/")
async def serve_index():
    return FileResponse(Path(__file__).parent / "index.html")


@app.get("/app")
async def serve_app():
    """Serve the Drone Fleet Coordinator application."""
    return FileResponse(Path(__file__).parent / "app.html")


@app.get("/tag")
async def serve_tag():
    """Serve the Police Chase Simulator."""
    return FileResponse(Path(__file__).parent / "tag.html")


@app.get("/reference")
async def serve_reference():
    """Serve the Rescue Coordination Center."""
    return FileResponse(Path(__file__).parent / "reference.html")


# ── Per-Environment API Routes ───────────────────────────────────────────

@app.get("/api/environments")
async def list_environments():
    """List all available environments with their training status."""
    envs = []
    for name, info in ENV_REGISTRY.items():
        state = ENV_STATES.get(name, {})
        envs.append({
            "name": name,
            "type": info.get("type", "unknown"),
            "description": info.get("description", ""),
            "has_trained_model": state.get("has_trained_model", False),
            "episode": state.get("episode", 0),
            "best_reward": state.get("best_reward", 0),
        })
    return JSONResponse({"environments": envs})


@app.get("/api/{scenario}/status")
async def get_env_status(scenario: str):
    """Get status for a specific environment dashboard."""
    env_name = get_env_for_route(scenario)
    state = load_env_state(env_name)
    return JSONResponse({
        "loaded": state["is_loaded"],
        "environment": env_name,
        "agents": state["agent_ids"],
        "episode": state.get("episode", 0),
        "best_reward": state.get("best_reward", 0),
        "has_trained_model": state.get("has_trained_model", False),
        "checkpoint": state.get("checkpoint_path", ""),
        "total_metrics": len(state.get("metrics", [])),
    })


@app.get("/api/{scenario}/metrics")
async def get_env_metrics(scenario: str):
    """Get training metrics for a specific environment."""
    env_name = get_env_for_route(scenario)
    state = load_env_state(env_name)
    metrics = state.get("metrics", [])
    if not metrics:
        return JSONResponse({"episodes": [], "rewards": [], "alphas": [], "betas": []})

    return JSONResponse({
        "episodes": [m.get("episode", i) for i, m in enumerate(metrics)],
        "rewards": [m.get("mean_reward", 0) for m in metrics],
        "alphas": [m.get("alpha", 0) for m in metrics],
        "betas": [m.get("beta", 0) for m in metrics],
        "team_rewards": [m.get("total_team_reward", 0) for m in metrics],
        "memory_counts": [m.get("memory_count", 0) for m in metrics],
        "llm_scores": [m.get("llm_score", 0) for m in metrics],
    })


@app.get("/api/{scenario}/memory")
async def get_env_memory(scenario: str):
    """Get memory patterns for a specific environment."""
    env_name = get_env_for_route(scenario)
    state = load_env_state(env_name)
    mem = state.get("memory_state")
    if not mem:
        return JSONResponse({"patterns": [], "total": 0})

    entries = mem.get("entries", {})
    patterns = []
    for key, entry in entries.items():
        patterns.append({
            "pattern": entry.get("pattern", key),
            "description": entry.get("description", ""),
            "frequency": entry.get("frequency", 1),
            "severity": entry.get("severity", 0.5),
            "confidence": entry.get("confidence", 0.5),
            "trend": entry.get("trend", "unknown"),
            "first_seen": entry.get("first_seen", 0),
            "last_seen": entry.get("last_seen", 0),
        })

    patterns.sort(key=lambda p: p["frequency"], reverse=True)
    return JSONResponse({
        "patterns": patterns,
        "total": len(patterns),
        "total_stored": mem.get("total_stored", 0),
        "total_rejected": mem.get("total_rejected", 0),
    })


@app.get("/api/{scenario}/reward-state")
async def get_env_reward_state(scenario: str):
    """Get reward evolution state for a specific environment."""
    env_name = get_env_for_route(scenario)
    state = load_env_state(env_name)
    rstate = state.get("reward_state")
    if not rstate:
        return JSONResponse({"alpha": 0, "beta": 0, "history": []})
    return JSONResponse({
        "alpha": rstate.get("alpha", 0),
        "beta": rstate.get("beta", 0),
        "alpha_history": rstate.get("alpha_history", []),
        "beta_history": rstate.get("beta_history", []),
    })


@app.get("/api/{scenario}/episode")
async def run_env_episode(scenario: str):
    """Run one episode for a specific environment."""
    env_name = get_env_for_route(scenario)
    state = load_env_state(env_name)
    if not state["is_loaded"]:
        return JSONResponse({"error": f"Environment {env_name} not loaded"}, status_code=400)

    frames = run_episode_for_env(env_name, max_steps=50)
    return JSONResponse({
        "frames": frames,
        "total_steps": len(frames),
        "environment": env_name,
        "has_trained_model": state.get("has_trained_model", False),
    })


# ── Legacy endpoints (backward compatibility) ────────────────────────────

@app.get("/api/status")
async def get_status():
    return await get_env_status("app")

@app.get("/api/metrics")
async def get_metrics():
    return await get_env_metrics("app")

@app.get("/api/memory")
async def get_memory():
    return await get_env_memory("app")

@app.get("/api/reward-state")
async def get_reward_state():
    return await get_env_reward_state("app")

@app.get("/api/episode")
async def run_single_episode():
    return await run_env_episode("app")


# ── WebSocket (supports env switching) ───────────────────────────────────

@app.websocket("/ws/simulate")
async def websocket_simulate(websocket: WebSocket):
    """Stream live simulation frames via WebSocket."""
    await websocket.accept()

    try:
        while True:
            msg = await websocket.receive_json()
            cmd = msg.get("command", "run")
            scenario = msg.get("scenario", "app")
            env_name = get_env_for_route(scenario)

            if cmd == "run":
                speed = msg.get("speed", 0.1)
                episodes = msg.get("episodes", 1)

                for ep in range(episodes):
                    frames = run_episode_for_env(env_name, max_steps=50)
                    for frame in frames:
                        frame["episode"] = ep
                        frame["environment"] = env_name
                        await websocket.send_json(frame)
                        await asyncio.sleep(speed)
                    await websocket.send_json({"type": "episode_end", "episode": ep})
                await websocket.send_json({"type": "done"})

            elif cmd == "stop":
                break

    except WebSocketDisconnect:
        pass


# ── Static files ─────────────────────────────────────────────────────────
demo_dir = Path(__file__).parent
if (demo_dir / "static").exists():
    app.mount("/static", StaticFiles(directory=str(demo_dir / "static")), name="static")


def main():
    parser = argparse.ArgumentParser(description="MARLF Demo Server")
    parser.add_argument("--port", type=int, default=8050, help="Server port")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Server host")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    # Pre-load all environments
    print("\n" + "=" * 60)
    print("  MARLF Multi-Environment Demo Server")
    print("=" * 60)
    print("  Loading environments...")

    for env_name in ENV_REGISTRY:
        load_env_state(env_name)

    print()
    for env_name, state in ENV_STATES.items():
        status = "✓ TRAINED" if state.get("has_trained_model") else "○ random"
        ep = state.get("episode", 0)
        best = state.get("best_reward", 0)
        n_metrics = len(state.get("metrics", []))
        print(f"  {status} | {env_name:25s} | ep={ep:5d} | best={best:8.2f} | {n_metrics} metrics")

    print()
    print(f"  🚁 Drone Fleet:      http://{args.host}:{args.port}/app")
    print(f"  🚔 Pursuit Chase:    http://{args.host}:{args.port}/tag")
    print(f"  🆘 Rescue Center:    http://{args.host}:{args.port}/reference")
    print("=" * 60 + "\n")

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
