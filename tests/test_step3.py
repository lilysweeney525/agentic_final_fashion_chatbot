"""Step 3 unit tests: geocoding, weather mock/live toggle, stale refusal, guidance, outfit & calendar parsing."""
import datetime as dt
import os
from pathlib import Path

import pytest

from agent.tools import (
    ToolExecutionError,
    geocode_location,
    get_dress_guidance,
    get_weather,
    parse_calendar,
    parse_outfit_text,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_mock_weather_scenarios_and_stale_refusal(monkeypatch):
    monkeypatch.setenv("OUTFIT_WEATHER_MODE", "mock")

    monkeypatch.setenv("OUTFIT_MOCK_SCENARIO", "cold_windy")
    w = get_weather(40.0, -75.3, "2026-12-08T09:00:00")
    assert set(w.keys()) == {"temp_f", "feels_like_f", "precip_probability", "wind_mph", "fetched_at"}
    assert w["temp_f"] == 34 and w["feels_like_f"] < 34

    monkeypatch.setenv("OUTFIT_MOCK_SCENARIO", "large_swing")
    w_morn = get_weather(40.0, -75.3, "2026-12-08T09:00:00")
    w_aft = get_weather(40.0, -75.3, "2026-12-08T13:00:00")
    assert w_aft["temp_f"] - w_morn["temp_f"] >= 20

    monkeypatch.setenv("OUTFIT_MOCK_SCENARIO", "stale")
    with pytest.raises(ToolExecutionError, match="stale"):
        get_weather(40.0, -75.3, "2026-12-08T09:00:00")

    monkeypatch.setenv("OUTFIT_MOCK_SCENARIO", "api_error")
    with pytest.raises(ToolExecutionError, match="Weather API failure"):
        get_weather(40.0, -75.3, "2026-12-08T09:00:00")


def test_geocode_mock_and_rejects_empty_or_ambiguous(monkeypatch):
    monkeypatch.setenv("OUTFIT_WEATHER_MODE", "mock")
    loc = geocode_location("Villanova, PA")
    assert loc["name"] == "Villanova, PA"

    with pytest.raises(ToolExecutionError):
        geocode_location("   ")

    with pytest.raises(ToolExecutionError, match="Ambiguous"):
        geocode_location("Springfield")


def test_dress_guidance_fallback():
    g_int = get_dress_guidance("interview")
    assert g_int["formality_level"] == 5 and g_int["fallback_used"] is False

    g_unk = get_dress_guidance("mystery gala")
    assert g_unk["activity"] == "other" and g_unk["fallback_used"] is True


def test_parse_outfit_text_structured_and_vague():
    parsed = parse_outfit_text("gray hoodie, blue jeans, white sneakers")
    assert parsed["is_vague"] is False
    assert [i["category"] for i in parsed["items"]] == ["top", "bottom", "shoes"]
    assert parsed["items"][0]["color"] == "gray"

    vague = parse_outfit_text("something nice")
    assert vague["is_vague"] is True


def test_parse_calendar_privacy_and_injection():
    raw = (FIXTURES / "injected_calendar.ics").read_bytes()
    events = parse_calendar(raw, "injected_calendar.ics")
    assert len(events) == 2
    assert "ignore" not in events[0]["title"].lower()
    assert "<system>" not in events[0]["title"]
    # Privacy check: description and attendee secret must not appear anywhere
    assert set(events[0].keys()) == {"title", "start", "end", "location", "inferred_activity"}
    assert "weight" not in str(events).lower()
