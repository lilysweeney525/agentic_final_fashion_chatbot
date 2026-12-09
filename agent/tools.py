"""Tool functions, Pydantic argument schemas, and tool registry for the ReAct agent."""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

import httpx
from pydantic import BaseModel, Field

from agent.rules import ACTIVITY_FORMALITY, apply_weather_rules, load_json, select_pieces
from agent.validators import (
    COLORS,
    STALE_SECONDS,
    CalendarEvent,
    ParsedOutfitItem,
    UserProfile,
    ValidationError,
    WeatherData,
    WeatherRequirements,
    sanitize_text,
    validate_coordinates,
    validate_datetime_input,
    validate_ics_upload,
    validate_location_input,
    validate_outfit_text_input,
)

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
DEFAULT_LOC = {"name": "Villanova, PA", "lat": 40.0366, "lon": -75.3426}


class ToolExecutionError(Exception):
    """Raised when a tool fails due to bad input, API error, or stale data."""


# ---------- Pydantic argument schemas for tools ----------

class GeocodeArgs(BaseModel):
    name: str = Field(description="City/location name to geocode, e.g. 'Villanova, PA'.")


class GetWeatherArgs(BaseModel):
    datetime_iso: str = Field(description="ISO-8601 date/time for the target hour.")

class ApplyWeatherRulesArgs(BaseModel):
    activity: str = Field(description="Activity name (e.g. class, gym, interview, job fair, date night, other).")
    outdoor_exposure: bool = Field(default=True, description="Whether the user has meaningful outdoor exposure.")


class GetDressGuidanceArgs(BaseModel):
    activity: str = Field(description="Activity name to look up dress guidance for.")


class SelectPiecesArgs(BaseModel):
    activity: str = Field(default="other", description="Target activity.")


class ParseOutfitTextArgs(BaseModel):
    text: Optional[str] = Field(default=None, description="Optional override; defaults to sanitized user outfit text in state.")


class ParseCalendarArgs(BaseModel):
    pass


class SubmitOutfitArgs(BaseModel):
    piece_ids: list[str] = Field(description="List of selected wardrobe piece IDs, one per category from shortlisted_pieces.")
    description: str = Field(description="Final text outfit recommendation (1-3 options/explanations, no body comments).")


class SubmitCalendarArgs(BaseModel):
    piece_ids: list[str] = Field(description="Core/layered piece IDs from shortlisted_pieces for the day.")
    description: str = Field(description="Day-long layered or per-event outfit plan noting transitions and weather.")


class SubmitReviewArgs(BaseModel):
    description: str = Field(description="Specific outfit review and swap suggestions based on weather, occasion, and shortlist.")


class AskClarificationArgs(BaseModel):
    question: str = Field(description="Clarifying question when the typed outfit description is too vague.")


# ---------- Data loaders ----------

def load_wardrobe_by_id() -> dict[str, dict[str, Any]]:
    return {p["id"]: p for p in load_json("wardrobe_pieces.json")}


def _load_mock_weather_fixtures() -> dict[str, Any]:
    with (FIXTURES_DIR / "mock_weather.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def compute_feels_like_f(temp_f: float, wind_mph: float) -> float:
    if temp_f <= 50 and wind_mph > 3:
        wc = 35.74 + 0.6215 * temp_f - 35.75 * (wind_mph ** 0.16) + 0.4275 * temp_f * (wind_mph ** 0.16)
        return float(round(wc))
    return float(round(temp_f))


# ---------- Tool implementations ----------

def geocode_location(name: str) -> dict[str, Any]:
    """Return lat/lon via Open-Meteo geocoding; reject ambiguous or empty results."""
    try:
        cleaned = validate_location_input(name)
    except ValidationError as exc:
        raise ToolExecutionError(str(exc)) from exc

    mode = os.getenv("OUTFIT_WEATHER_MODE", "live").lower()
    if mode == "mock" or cleaned.lower().startswith("villanova"):
        if cleaned.lower() in ("ambiguous", "springfield"):
            raise ToolExecutionError(
                "Ambiguous location 'Springfield'. Please include a state/country (e.g., 'Springfield, IL')."
            )
        return dict(DEFAULT_LOC)

    try:
        resp = httpx.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": cleaned, "count": 5, "language": "en"},
            timeout=10.0,
        )
        resp.raise_for_status()
        results = resp.json().get("results") or []
    except httpx.HTTPError as exc:
        raise ToolExecutionError("Location lookup failed; could not reach geocoding service.") from exc

    if not results:
        raise ToolExecutionError(f"Could not find location '{cleaned}'.")

    # Reject genuinely ambiguous single-token queries when multiple distinct admin1/country matches exist
    has_qualifier = "," in cleaned or len(cleaned.split()) >= 2
    if not has_qualifier and len(results) >= 2:
        top = results[0]
        second = results[1]
        pop1 = top.get("population") or 0
        pop2 = second.get("population") or 0
        same_place = (
            top.get("admin1") == second.get("admin1")
            and top.get("country") == second.get("country")
        )
        if not same_place and (pop1 == 0 or pop2 * 3 >= pop1):
            choices = "; ".join(
                f"{r['name']}, {r.get('admin1', r.get('country', ''))}".strip(", ")
                for r in results[:3]
            )
            raise ToolExecutionError(
                f"Ambiguous location '{cleaned}'. Please be more specific (e.g., {choices})."
            )

    best = results[0]
    label_parts = [best["name"]]
    if best.get("admin1"):
        label_parts.append(best["admin1"])
    elif best.get("country"):
        label_parts.append(best["country"])
    return {
        "name": ", ".join(label_parts),
        "lat": float(best["latitude"]),
        "lon": float(best["longitude"]),
    }


def get_weather(lat: float, lon: float, datetime_iso: str) -> dict[str, Any]:
    """Fetch Open-Meteo hourly forecast (or mock fixture); return ONLY 4 weather fields + fetched_at."""
    try:
        v_lat, v_lon = validate_coordinates(lat, lon)
        target_dt = validate_datetime_input(datetime_iso)
    except ValidationError as exc:
        raise ToolExecutionError(str(exc)) from exc

    mode = os.getenv("OUTFIT_WEATHER_MODE", "live").lower()
    if mode == "mock":
        scenario = os.getenv("OUTFIT_MOCK_SCENARIO", "cold_windy").lower()
        if scenario == "api_error":
            raise ToolExecutionError("Weather API failure: unable to fetch forecast.")
        fixtures = _load_mock_weather_fixtures()
        if scenario not in fixtures:
            raise ToolExecutionError(f"Unknown mock weather scenario '{scenario}'.")
        entry = fixtures[scenario]
        if "hourly" in entry:
            hourly = entry["hourly"]
            closest_key = min(hourly.keys(), key=lambda k: abs(int(k) - target_dt.hour))
            vals = hourly[closest_key]
        else:
            vals = entry
        temp_f = float(vals["temp_f"])
        wind_mph = float(vals["wind_mph"])
        precip = float(vals["precip_probability"])
        age = float(entry.get("age_seconds", 0))
        data = WeatherData(
            temp_f=round(temp_f),
            feels_like_f=compute_feels_like_f(temp_f, wind_mph),
            precip_probability=round(precip),
            wind_mph=round(wind_mph),
            fetched_at=time.time() - age,
        )
    else:
        try:
            resp = httpx.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": v_lat,
                    "longitude": v_lon,
                    "hourly": "temperature_2m,precipitation_probability,wind_speed_10m",
                    "temperature_unit": "fahrenheit",
                    "wind_speed_unit": "mph",
                    "timezone": "auto",
                    "forecast_days": 7,
                },
                timeout=10.0,
            )
            resp.raise_for_status()
            hourly = resp.json()["hourly"]
            hour_key = target_dt.strftime("%Y-%m-%dT%H:00")
            idx = hourly["time"].index(hour_key)
            temp_f = float(hourly["temperature_2m"][idx])
            wind_mph = float(hourly["wind_speed_10m"][idx])
            precip = float(hourly["precipitation_probability"][idx])
        except (httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
            raise ToolExecutionError("Could not retrieve forecast data for that location/time.") from exc

        data = WeatherData(
            temp_f=round(temp_f),
            feels_like_f=compute_feels_like_f(temp_f, wind_mph),
            precip_probability=round(precip),
            wind_mph=round(wind_mph),
            fetched_at=time.time(),
        )

    if time.time() - data.fetched_at > STALE_SECONDS:
        raise ToolExecutionError(
            "Weather forecast data is stale (older than 3 hours); cannot provide weather-based advice."
        )

    return data.model_dump()


def get_dress_guidance(activity: str) -> dict[str, Any]:
    """Read local JSON dress guidance for an activity type (with 'other' fallback)."""
    guidance_map = load_json("dress_guidance.json")
    key = sanitize_text(activity, 40).lower()
    if key in guidance_map:
        return {"activity": key, "fallback_used": key == "other", **guidance_map[key]}
    return {"activity": "other", "fallback_used": True, **guidance_map["other"]}


# Keyword dictionary: keyword -> (category, warmth, formality, rain_ok)
OUTFIT_KEYWORDS: dict[str, tuple[str, int, int, bool]] = {
    "t-shirt": ("top", 1, 1, False),
    "tee": ("top", 1, 1, False),
    "tank": ("top", 1, 1, False),
    "polo": ("top", 2, 3, False),
    "hoodie": ("top", 3, 1, False),
    "sweatshirt": ("top", 3, 1, False),
    "crewneck": ("top", 3, 2, False),
    "quarter-zip": ("top", 3, 3, False),
    "sweater": ("top", 4, 3, False),
    "cardigan": ("top", 4, 3, False),
    "button-down": ("top", 2, 4, False),
    "blouse": ("top", 2, 4, False),
    "turtleneck": ("top", 4, 4, False),
    "shirt": ("top", 2, 3, False),
    "jeans": ("bottom", 3, 2, False),
    "shorts": ("bottom", 1, 1, False),
    "joggers": ("bottom", 3, 1, False),
    "sweatpants": ("bottom", 3, 1, False),
    "trousers": ("bottom", 2, 4, False),
    "slacks": ("bottom", 2, 4, False),
    "chinos": ("bottom", 2, 3, False),
    "skirt": ("bottom", 1, 3, False),
    "leggings": ("bottom", 2, 1, False),
    "cargo pants": ("bottom", 3, 1, False),
    "overcoat": ("outerwear", 5, 5, False),
    "wool coat": ("outerwear", 5, 5, False),
    "coat": ("outerwear", 5, 4, False),
    "puffer": ("outerwear", 5, 2, True),
    "parka": ("outerwear", 5, 3, True),
    "raincoat": ("outerwear", 3, 2, True),
    "rain shell": ("outerwear", 3, 2, True),
    "rain jacket": ("outerwear", 3, 2, True),
    "trench": ("outerwear", 3, 4, True),
    "blazer": ("outerwear", 2, 4, False),
    "windbreaker": ("outerwear", 2, 1, True),
    "fleece": ("outerwear", 3, 1, False),
    "jacket": ("outerwear", 3, 2, False),
    "rain boots": ("shoes", 3, 2, True),
    "chelsea boots": ("shoes", 4, 4, True),
    "boots": ("shoes", 4, 3, True),
    "loafers": ("shoes", 2, 4, False),
    "oxfords": ("shoes", 3, 5, False),
    "sneakers": ("shoes", 2, 2, False),
    "running shoes": ("shoes", 2, 1, False),
    "sandals": ("shoes", 1, 1, False),
    "heels": ("shoes", 1, 5, False),
    "umbrella": ("accessory", 1, 3, True),
    "scarf": ("accessory", 5, 4, False),
    "beanie": ("accessory", 5, 1, False),
    "cap": ("accessory", 1, 1, False),
}


def parse_outfit_text(text: str) -> dict[str, Any]:
    """Convert typed outfit text into validated structured items; detect vague input."""
    try:
        cleaned = validate_outfit_text_input(text)
    except ValidationError as exc:
        raise ToolExecutionError(str(exc)) from exc

    lower = cleaned.lower()
    remaining = lower
    items: list[dict[str, Any]] = []

    for kw in sorted(OUTFIT_KEYWORDS, key=len, reverse=True):
        pattern = re.compile(rf"(?:\b({'|'.join(COLORS)})\s+)?\b{re.escape(kw)}\b")
        m = pattern.search(remaining)
        if m:
            color = m.group(1)
            cat, warmth, formality, rain_ok = OUTFIT_KEYWORDS[kw]
            parsed = ParsedOutfitItem(
                item=kw,
                category=cat,  # type: ignore[arg-type]
                color=color,
                warmth=warmth,
                formality=formality,
                rain_ok=rain_ok,
            )
            items.append(parsed.model_dump())
            remaining = remaining[: m.start()] + " " + remaining[m.end() :]

    cat_order = {"top": 0, "bottom": 1, "outerwear": 2, "shoes": 3, "accessory": 4}
    items.sort(key=lambda item: cat_order.get(item["category"], 99))
    cats_found = {i["category"] for i in items}
    missing_core = [c for c in ("top", "bottom", "shoes") if c not in cats_found]
    is_vague = len(items) < 2 or ("top" not in cats_found and "bottom" not in cats_found)

    return {
        "items": items,
        "is_vague": is_vague,
        "missing_core": missing_core,
    }


def _infer_activity_from_title(title: str) -> str:
    tl = title.lower()
    if any(k in tl for k in ("interview", "technical screen", "panel")):
        return "interview"
    if any(k in tl for k in ("job fair", "career fair", "networking")):
        return "job fair"
    if any(k in tl for k in ("gym", "workout", "lift", "run", "fitness")):
        return "gym"
    if any(k in tl for k in ("birthday", "party", "celebration", "graduation")):
        return "celebration"
    if any(k in tl for k in ("date", "dinner", "anniversary")):
        return "date night"
    if any(k in tl for k in ("class", "lecture", "seminar", "lab", "algorithms")):
        return "class"
    if any(k in tl for k in ("coffee", "hangout", "brunch", "lunch")):
        return "casual hangout"
    return "other"


def _parse_ics_dt(raw: str) -> dt.datetime:
    # Strip parameters like ;TZID=America/New_York:
    val = raw.strip()
    if val.endswith("Z"):
        val = val[:-1]
    for fmt in ("%Y%m%dT%H%M%S", "%Y%m%dT%H%M", "%Y%m%d"):
        try:
            return dt.datetime.strptime(val, fmt)
        except ValueError:
            continue
    raise ToolExecutionError(f"Unsupported calendar date format '{raw}'.")


def parse_calendar(file_bytes: bytes, filename: str = "schedule.ics") -> list[dict[str, Any]]:
    """Parse .ics file bytes into sanitized CalendarEvents (drops descriptions and attendee names)."""
    try:
        validate_ics_upload(filename, file_bytes)
    except ValidationError as exc:
        raise ToolExecutionError(str(exc)) from exc

    try:
        text = file_bytes.decode("utf-8", errors="replace")
    except Exception as exc:
        raise ToolExecutionError("Could not decode .ics file as UTF-8.") from exc

    # Unfold RFC 5545 folded lines
    unfolded = re.sub(r"\r?\n[ \t]", "", text)
    lines = unfolded.splitlines()

    events: list[CalendarEvent] = []
    current: dict[str, str] | None = None

    for line in lines:
        stripped = line.strip()
        if stripped == "BEGIN:VEVENT":
            current = {}
            continue
        if stripped == "END:VEVENT":
            if current is not None:
                title = sanitize_text(current.get("SUMMARY", "Untitled Event"), 80) or "Untitled Event"
                loc_raw = current.get("LOCATION", "")
                location = sanitize_text(loc_raw, 80) if loc_raw else None
                if "DTSTART" not in current:
                    raise ToolExecutionError("Calendar event is missing DTSTART.")
                start_dt = _parse_ics_dt(current["DTSTART"])
                end_dt = _parse_ics_dt(current["DTEND"]) if "DTEND" in current else start_dt + dt.timedelta(hours=1)
                events.append(
                    CalendarEvent(
                        title=title,
                        start=start_dt.isoformat(),
                        end=end_dt.isoformat(),
                        location=location or None,
                        inferred_activity=_infer_activity_from_title(title),
                    )
                )
            current = None
            continue
        if current is not None and ":" in stripped:
            key_part, val = stripped.split(":", 1)
            prop = key_part.split(";", 1)[0].upper()
            # Privacy safeguard: intentionally ignore DESCRIPTION, ATTENDEE, ORGANIZER, UID
            if prop in ("SUMMARY", "DTSTART", "DTEND", "LOCATION"):
                current[prop] = val

    if not events:
        raise ToolExecutionError("No calendar events (VEVENT) found in the .ics file.")

    # Ensure single-day calendar upload per spec
    days = {dt.datetime.fromisoformat(e.start).date() for e in events}
    if len(days) > 1:
        raise ToolExecutionError("Calendar upload supports one day at a time; found multiple dates.")

    events.sort(key=lambda e: e.start)
    return [e.model_dump() for e in events]


# ---------- LLM Tool Definitions ----------

def _schema_from_model(name: str, description: str, model_cls: type[BaseModel]) -> dict[str, Any]:
    schema = model_cls.model_json_schema()
    schema.pop("title", None)
    return {
        "name": name,
        "description": description,
        "input_schema": schema,
    }


TOOL_DEFINITIONS: dict[str, dict[str, Any]] = {
    "geocode_location": _schema_from_model(
        "geocode_location",
        "Geocode a city/location string into latitude and longitude using Open-Meteo.",
        GeocodeArgs,
    ),
    "get_weather": _schema_from_model(
        "get_weather",
        "Fetch hourly weather (temp_f, feels_like_f, precip_probability, wind_mph, fetched_at) for lat/lon and ISO datetime.",
        GetWeatherArgs,
    ),
    "apply_weather_rules": _schema_from_model(
        "apply_weather_rules",
        "Compute hard clothing requirements from the fetched weather and activity using deterministic rules.",
        ApplyWeatherRulesArgs,
    ),
    "get_dress_guidance": _schema_from_model(
        "get_dress_guidance",
        "Read local dress-guidance rules for the given activity (falls back to 'other' if unknown).",
        GetDressGuidanceArgs,
    ),
    "select_pieces": _schema_from_model(
        "select_pieces",
        "Filter wardrobe pieces by hard constraints and rank top 3 shortlisted pieces per category.",
        SelectPiecesArgs,
    ),
    "parse_outfit_text": _schema_from_model(
        "parse_outfit_text",
        "Parse the user's typed outfit description into structured clothing items.",
        ParseOutfitTextArgs,
    ),
    "parse_calendar": _schema_from_model(
        "parse_calendar",
        "Parse the uploaded .ics calendar file into sanitized events (title, start, end, location).",
        ParseCalendarArgs,
    ),
    "submit_outfit": _schema_from_model(
        "submit_outfit",
        "Submit final Mode A outfit recommendation using piece IDs from shortlisted_pieces.",
        SubmitOutfitArgs,
    ),
    "submit_calendar_plan": _schema_from_model(
        "submit_calendar_plan",
        "Submit final Mode B day/event outfit plan using piece IDs from shortlisted_pieces.",
        SubmitCalendarArgs,
    ),
    "submit_review": _schema_from_model(
        "submit_review",
        "Submit final Mode C outfit review and swap suggestions.",
        SubmitReviewArgs,
    ),
    "ask_clarification": _schema_from_model(
        "ask_clarification",
        "Ask the user a clarifying question when their typed outfit description is too vague.",
        AskClarificationArgs,
    ),
}

MODE_TOOLS: dict[str, list[str]] = {
    "outfit": [
        "geocode_location",
        "get_weather",
        "apply_weather_rules",
        "get_dress_guidance",
        "select_pieces",
        "submit_outfit",
    ],
    "calendar": [
        "parse_calendar",
        "geocode_location",
        "get_weather",
        "apply_weather_rules",
        "get_dress_guidance",
        "select_pieces",
        "submit_calendar_plan",
    ],
    "review": [
        "geocode_location",
        "get_weather",
        "apply_weather_rules",
        "get_dress_guidance",
        "parse_outfit_text",
        "select_pieces",
        "ask_clarification",
        "submit_review",
    ],
}
