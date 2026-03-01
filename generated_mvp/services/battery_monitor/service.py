import json
from datetime import datetime, timezone

state = {}

def process(topic: str, payload: dict) -> dict:
    value = payload.get("value", 0)
    timestamp = payload.get("timestamp",
        datetime.now(timezone.utc).isoformat())
    signal = topic.split("/")[-1]

    # Health computation for battery service
    health = value
    health = max(0.0, min(100.0, float(health)))

    state[signal] = {
        "value": value, "health": health,
        "timestamp": timestamp
    }
    return {
        "signal": signal,
        "value": float(value),
        "health": float(health),
        "timestamp": timestamp
    }