import json
from datetime import datetime, timezone

state = {}

def process(topic: str, payload: dict) -> dict:
    value = payload.get("value", 0)
    timestamp = payload.get("timestamp",
        datetime.now(timezone.utc).isoformat())
    signal = topic.split("/")[-1]

    # Health computation for TYRE service
    if 2.0 <= value <= 2.8:
        health = 100
    elif value == 1.5:
        health = 50
    elif value == 0.5:
        health = 10
    else:
        health = min(100, max(0, (value / 2.5) * 100))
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