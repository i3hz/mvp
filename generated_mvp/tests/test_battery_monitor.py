import pytest
from service import process

def test_normal_value():
    topic = "vehicle/battery/soc"
    payload = {"value": 80.0, "timestamp": "2025-01-01T00:00:00Z"}
    result = process(topic, payload)
    assert result["health"] > 50

def test_critical_value():
    topic = "vehicle/battery/soc"
    payload = {"value": 5.0, "timestamp": "2025-01-01T00:00:00Z"}
    result = process(topic, payload)
    assert result["health"] < 30

def test_result_keys():
    topic = "vehicle/battery/soc"
    payload = {"value": 80.0, "timestamp": "2025-01-01T00:00:00Z"}
    result = process(topic, payload)
    assert set(result.keys()) == {"signal", "value", "health", "timestamp"}

def test_health_bounds():
    topic = "vehicle/battery/soc"
    payload = {"value": 100.0, "timestamp": "2025-01-01T00:00:00Z"}
    result = process(topic, payload)
    assert 0 <= result["health"] <= 100

    payload = {"value": 0.0, "timestamp": "2025-01-01T00:00:00Z"}
    result = process(topic, payload)
    assert 0 <= result["health"] <= 100

def test_zero_value():
    topic = "vehicle/battery/soc"
    payload = {"value": 0.0, "timestamp": "2025-01-01T00:00:00Z"}
    process(topic, payload)

def test_negative_value():
    topic = "vehicle/battery/soc"
    payload = {"value": -10.0, "timestamp": "2025-01-01T00:00:00Z"}
    result = process(topic, payload)
    assert 0 <= result["health"] <= 100