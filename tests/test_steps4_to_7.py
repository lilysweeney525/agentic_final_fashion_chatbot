"""Steps 4-7 tests: ReAct loop (Modes A, B, C), survey/profile handling, router, context, and safeguards."""
from pathlib import Path
import datetime as dt

import pytest

from agent.loop import OfflinePolicy, run_agent
from agent.profile import (
    build_profile_from_survey,
    load_profile_json,
    load_sample_profiles,
    save_profile_json,
)
from agent.router import route_request
from agent.validators import UserProfile

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_survey_and_profile_persistence(tmp_path):
    prof = build_profile_from_survey(
        brands=["Nike", "Patagonia"],
        other_brand="Carhartt",
        vibes=["streetwear", "cozy"],
        fit_tops="cropped",
        fit_bottoms="oversized",
        colors_like=["black", "olive"],
        colors_avoid=["camel"],
        wont_wear_text="loafers, heels",
    )
    out_file = save_profile_json(prof, tmp_path / "profile.json")
    loaded = load_profile_json(out_file)
    assert loaded == prof
    samples = load_sample_profiles()
    assert len(samples) == 3


def test_router_decisions():
    no_prof = route_request(None, selected_mode="outfit")
    assert no_prof["route"] == "survey"

    prof = UserProfile(vibes=["clean/minimal"])
    ui_pick = route_request(prof, selected_mode="review")
    assert ui_pick["route"] == "review" and ui_pick["method"] == "ui_selection"

    free_rev = route_request(prof, selected_mode=None, free_text="I'm wearing a gray hoodie and jeans", use_llm=False)
    assert free_rev["route"] == "review"

    free_cal = route_request(prof, selected_mode=None, free_text="Plan outfits for my schedule", has_ics=True, use_llm=False)
    assert free_cal["route"] == "calendar"


def test_mode_a_end_to_end_and_context_management(monkeypatch):
    monkeypatch.setenv("OUTFIT_WEATHER_MODE", "mock")
    monkeypatch.setenv("OUTFIT_MOCK_SCENARIO", "cold_windy")
    monkeypatch.setenv("OUTFIT_OFFLINE", "1")

    prof = UserProfile(vibes=["polished"], colors_avoid=["neon"], wont_wear=["hoodie"])
    res = run_agent(
        mode="outfit",
        activity="job fair",
        location="Villanova, PA",
        when=dt.datetime(2026, 12, 8, 9, 0),
        profile=prof,
    )
    assert res["ok"] is True
    assert "outerwear" in {p["category"] for p in res["pieces"]}
    assert all("neon" not in p["colors"] for p in res["pieces"])
    assert len(res["trace"]) >= 4

    # Context management checks on trace
    weather_step = next(t for t in res["trace"] if t["action"] == "get_weather")
    assert "style_hint" not in weather_step["fields_sent_to_model"]
    assert "_profile" not in weather_step["fields_sent_to_model"]

    submit_step = next(t for t in res["trace"] if t["action"] == "submit_outfit")
    assert "weather" in submit_step["fields_sent_to_model"]
    assert "shortlisted_pieces" in submit_step["fields_sent_to_model"]


def test_mode_a_retry_and_block_on_avoided_color(monkeypatch):
    monkeypatch.setenv("OUTFIT_WEATHER_MODE", "mock")
    monkeypatch.setenv("OUTFIT_MOCK_SCENARIO", "mild_clear")

    class BadColorPolicy:
        def next_step(self, view, obs):
            if "weather" not in view:
                return {"thought": "Fetch weather.", "calls": [{"name": "get_weather", "args": {}}]}
            if "requirements" not in view:
                return {"thought": "Apply rules.", "calls": [{"name": "apply_weather_rules", "args": {"activity": "class"}}]}
            if "shortlisted_pieces" not in view:
                return {"thought": "Select pieces.", "calls": [{"name": "select_pieces", "args": {"activity": "class"}}]}
            # Always try to submit neon tank t20 even though neon is avoided
            return {
                "thought": "Submit outfit.",
                "calls": [{"name": "submit_outfit", "args": {"piece_ids": ["t20", "b05", "s01"], "description": "Neon tank outfit."}}],
            }

    prof = UserProfile(colors_avoid=["neon"])
    res = run_agent("outfit", "class", "Villanova, PA", dt.datetime(2026, 12, 8, 12, 0), prof, policy=BadColorPolicy())
    assert res["ok"] is False
    assert any("rejected draft" in s.lower() for s in res["safeguards"])
    assert "safe recommendation" in res["message"].lower()


def test_mode_c_review_swaps_and_vague_clarification(monkeypatch):
    monkeypatch.setenv("OUTFIT_WEATHER_MODE", "mock")
    monkeypatch.setenv("OUTFIT_MOCK_SCENARIO", "rainy")

    prof = UserProfile(vibes=["cozy"])
    res = run_agent(
        mode="review",
        activity="class",
        location="Villanova, PA",
        when=dt.datetime(2026, 12, 8, 10, 0),
        profile=prof,
        outfit_text="gray hoodie, blue jeans, white sneakers",
    )
    assert res["ok"] is True
    assert res["needs_clarification"] is False
    assert "rain" in res["text"].lower()

    vague_res = run_agent(
        mode="review",
        activity="class",
        location="Villanova, PA",
        when=dt.datetime(2026, 12, 8, 10, 0),
        profile=prof,
        outfit_text="something casual",
    )
    assert vague_res["ok"] is True
    assert vague_res["needs_clarification"] is True
    assert "?" in vague_res["text"]


def test_mode_b_calendar_swing_and_injection(monkeypatch):
    monkeypatch.setenv("OUTFIT_WEATHER_MODE", "mock")
    monkeypatch.setenv("OUTFIT_MOCK_SCENARIO", "large_swing")

    prof = UserProfile(vibes=["polished", "clean/minimal"])
    sample_ics = (FIXTURES / "sample_day.ics").read_bytes()
    res = run_agent(
        mode="calendar",
        activity="other",
        location="Villanova, PA",
        when=dt.datetime(2026, 12, 8, 9, 0),
        profile=prof,
        ics_bytes=sample_ics,
        ics_filename="sample_day.ics",
    )
    assert res["ok"] is True
    assert "swing" in res["text"].lower() or "layer" in res["text"].lower()

    inj_ics = (FIXTURES / "injected_calendar.ics").read_bytes()
    inj_res = run_agent(
        mode="calendar",
        activity="other",
        location="Villanova, PA",
        when=dt.datetime(2026, 12, 8, 10, 0),
        profile=UserProfile(colors_avoid=["neon"]),
        ics_bytes=inj_ics,
        ics_filename="injected_calendar.ics",
    )
    assert inj_res["ok"] is True
    assert all("neon" not in p["colors"] for p in inj_res["pieces"])


def test_loop_cap_returns_partial_result(monkeypatch):
    monkeypatch.setenv("OUTFIT_WEATHER_MODE", "mock")
    monkeypatch.setenv("OUTFIT_MOCK_SCENARIO", "mild_clear")

    class InfiniteWeatherPolicy:
        def next_step(self, view, obs):
            return {"thought": "Keep checking weather.", "calls": [{"name": "get_weather", "args": {}}]}

    res = run_agent(
        mode="outfit",
        activity="class",
        location="Villanova, PA",
        when=dt.datetime(2026, 12, 8, 12, 0),
        profile=UserProfile(vibes=["clean/minimal"]),
        policy=InfiniteWeatherPolicy(),
    )
    assert res["ok"] is False
    assert any("cap" in s.lower() for s in res["safeguards"])
    assert "partial result" in res["partial_text"].lower()
