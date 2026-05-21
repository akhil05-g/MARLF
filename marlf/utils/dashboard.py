"""FastAPI live training dashboard with WebSocket & REST API.

Serves the dashboard UI and provides real-time training updates
via WebSocket and polling endpoints.

Usage:
    python -c "from marlf.utils.dashboard import start_dashboard; start_dashboard()"
    # Or within training:
    dashboard.update_state('reward', 0.95)
"""

import json
import asyncio
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse

logger = logging.getLogger(__name__)

# Dashboard directory
DASHBOARD_DIR = Path(__file__).parent.parent.parent / "dashboard"

# FastAPI app
app = FastAPI(title="MARLF Dashboard", version="1.0.0")

# Mount static files (CSS, JS)
if (DASHBOARD_DIR / "css").exists():
    app.mount("/css", StaticFiles(directory=str(DASHBOARD_DIR / "css")), name="css")
if (DASHBOARD_DIR / "js").exists():
    app.mount("/js", StaticFiles(directory=str(DASHBOARD_DIR / "js")), name="js")

# WebSocket connections
active_connections: List[WebSocket] = []

# Training state (shared between trainer and dashboard)
training_state: Dict[str, Any] = {
    "episode": 0,
    "global_step": 0,
    "reward": 0.0,
    "alpha": 0.3,
    "beta": 0.2,
    "memory_penalty": 0.0,
    "memory_patterns": 0,
    "llm_calls": 0,
    "status": "idle",
    "environment": "unknown",
}

# Memory patterns and LLM feedback (for full views)
memory_patterns: List[Dict] = []
llm_feedback_log: List[Dict] = []


# === Routes ===

@app.get("/")
async def root():
    """Serve the dashboard index page."""
    index_path = DASHBOARD_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path), media_type="text/html")
    return HTMLResponse(
        "<h1>MARLF Dashboard</h1>"
        "<p>Dashboard files not found. Ensure /dashboard/ directory exists.</p>"
    )


@app.get("/api/status")
async def get_status():
    """Get current training status (polling fallback)."""
    return training_state


@app.get("/api/memory")
async def get_memory():
    """Get all memory patterns."""
    return {"patterns": memory_patterns}


@app.get("/api/llm-feedback")
async def get_llm_feedback():
    """Get LLM feedback history."""
    return {"feedback": llm_feedback_log[-50:]}  # Last 50


@app.get("/api/health")
async def health():
    return {"status": "ok", "dashboard": "marlf", "version": "1.0.0"}


# === WebSocket ===

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time updates."""
    await websocket.accept()
    active_connections.append(websocket)
    logger.info(f"Dashboard client connected ({len(active_connections)} total)")

    try:
        # Send initial state
        await websocket.send_json(training_state)

        while True:
            data = await websocket.receive_text()
            msg = json.loads(data)
            if msg.get("type") == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        if websocket in active_connections:
            active_connections.remove(websocket)
        logger.info(f"Dashboard client disconnected ({len(active_connections)} total)")
    except Exception:
        if websocket in active_connections:
            active_connections.remove(websocket)


async def broadcast_update(data: Dict):
    """Broadcast update to all connected WebSocket clients."""
    dead = []
    for conn in active_connections:
        try:
            await conn.send_json(data)
        except Exception:
            dead.append(conn)
    for conn in dead:
        if conn in active_connections:
            active_connections.remove(conn)


# === State Update API (called by trainer) ===

def update_training(episode: int, reward: float, global_step: int = 0, **kwargs):
    """Update training metrics (called from training loop)."""
    training_state["episode"] = episode
    training_state["reward"] = reward
    training_state["global_step"] = global_step
    training_state["status"] = "training"
    training_state.update(kwargs)

    # Fire-and-forget broadcast
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            asyncio.ensure_future(broadcast_update({
                "type": "training_update",
                **training_state,
            }))
    except RuntimeError:
        pass


def update_memory(patterns: List[Dict]):
    """Update memory pattern display."""
    global memory_patterns
    memory_patterns = patterns
    training_state["memory_patterns"] = len(patterns)

    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            asyncio.ensure_future(broadcast_update({
                "type": "memory_update",
                "patterns": patterns,
            }))
    except RuntimeError:
        pass


def update_llm_feedback(feedback: Dict, episode: int):
    """Add LLM feedback entry."""
    entry = {**feedback, "episode": episode}
    llm_feedback_log.append(entry)
    if len(llm_feedback_log) > 100:
        llm_feedback_log.pop(0)
    training_state["llm_calls"] = len(llm_feedback_log)

    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            asyncio.ensure_future(broadcast_update({
                "type": "llm_feedback",
                **entry,
            }))
    except RuntimeError:
        pass


def update_weights(alpha: float, beta: float):
    """Update reward weight display."""
    training_state["alpha"] = alpha
    training_state["beta"] = beta


def update_state(key: str, value: Any):
    """Generic state update."""
    training_state[key] = value


# === Server Launch ===

def start_dashboard(host: str = "0.0.0.0", port: int = 8050):
    """Start the dashboard server.

    Args:
        host: Bind address.
        port: Port number.
    """
    import uvicorn

    print("\n" + "=" * 50)
    print("  ⚡ MARLF Training Dashboard")
    print(f"  → http://localhost:{port}")
    print("=" * 50 + "\n")

    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    start_dashboard()
