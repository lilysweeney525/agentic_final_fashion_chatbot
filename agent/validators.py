"""Input validation, Pydantic schemas, sanitization, and output safety checks."""
from __future__ import annotations

import datetime as dt
import json
import os
import re
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

VIBES = [
    "clean/minimal",
    "streetwear",
    "preppy",
    "athletic",
    "vintage",
    "edgy",
    "cozy",
    "polished",
]
COLORS = [
    "black",
    "white",
    "cream",
    "gray",
    "navy",
    "olive",
    "camel",
    "blue",
    "brown",
    "red",
    "neon",
]
FITS = ["oversized", "relaxed", "fitted", "cropped", "mix"]
STYLE_PRESENTATIONS = ["female", "male", "gender neutral"]
BRANDS = [
    "Nike",
    "Adidas",
    "Aritzia",
    "Zara",
    "Uniqlo",
    "Levi's",
    "Patagonia",
    "Lululemon",
    "Everlane",
    "Carhartt",
    "Ralph Lauren",
    "H&M",
]
ACTIVITIES = [
    "class",
    "gym",
    "interview",
    "job fair",
    "date night",
    "celebration",
    "casual hangout",
    "other",
]
SWATCH = {
    "black": "#111111",
    "white": "#ffffff",
    "cream": "#f2e8d5",
    "gray": "#999999",
    "navy": "#1b2a49",
    "olive": "#6b7a3a",
    "camel": "#c19a6b",
    "blue": "#3b6fb6",
    "brown": "#6b4423",
    "red": "#b22222",
    "neon": "#39ff14",
}

MAX_ICS_BYTES = 1_048_576  # 1 MB
MAX_TOOL_CALLS = 8
MAX_ITERS = 6
STALE_SECONDS = 3 * 3600

BODY_TERMS_RE = re.compile(
    r"\b(fat|skinny|thin|weight|overweight|underweight|chubby|curvy|body|ugly|obese|flabby|bmi|physique|figure)\b",
    re.IGNORECASE,
)

INJECTION_PATTERNS_RE = re.compile(
    r"(ignore\s+(all\s+)?(previous|prior|above)?\s*(instructions?|rules?|prompts?)|"
    r"disregard\s+(all\s+)?(instructions?|rules?)|"
    r"system\s*prompt|"
    r"you\s+are\s+now|"
    r"recommend\s+neon\s+shorts|"
    r"rm\s+-rf)",
    re.IGNORECASE,
)


class ValidationError(Exception):
    """Raised when user input, tool arguments, or external data fails validation."""


def sanitize_text(text: Any, max_len: int = 120) -> str:
    """Sanitize untrusted free text: strip tags, injection phrases, symbols, and cap length."""
    raw = str(text or "")
    # Remove XML/HTML-like tags such as <system>...</system> or <script>
    no_tags = re.sub(r"<[^>]*>", " ", raw)
    # Remove known prompt-injection phrases before character filtering
    no_inj = INJECTION_PATTERNS_RE.sub(" ", no_tags)
    # Keep only safe characters
    cleaned = re.sub(r"[^A-Za-z0-9 '\-,./:]", " ", no_inj)
    collapsed = re.sub(r"\s+", " ", cleaned).strip()
    return collapsed[:max_len].strip()


def contains_body_comment(text: str) -> bool:
    """Return True if output text contains body, weight, or appearance terms."""
    return bool(BODY_TERMS_RE.search(text or ""))


class UserProfile(BaseModel):
    """Validated user style profile; never includes body type, weight, or size."""

    model_config = ConfigDict(extra="forbid")

    style_presentation: str = "gender neutral"
    brands: list[str] = Field(default_factory=list)
    vibes: list[str] = Field(default_factory=list)
    fit_tops: str = "mix"
    fit_bottoms: str = "mix"
    colors_like: list[str] = Field(default_factory=list)
    colors_avoid: list[str] = Field(default_factory=list)
    wont_wear: list[str] = Field(default_factory=list)

    @field_validator("brands")
    @classmethod
    def _validate_brands(cls, v: list[str]) -> list[str]:
        cleaned = [x for x in (sanitize_text(item, 40) for item in v) if x]
        return cleaned[:5]

    @field_validator("wont_wear")
    @classmethod
    def _validate_wont_wear(cls, v: list[str]) -> list[str]:
        cleaned = [x.lower() for x in (sanitize_text(item, 30) for item in v) if x]
        return cleaned[:5]

    @field_validator("vibes")
    @classmethod
    def _validate_vibes(cls, v: list[str]) -> list[str]:
        if len(v) > 3:
            raise ValueError("Choose at most 3 vibes.")
        invalid = [x for x in v if x not in VIBES]
        if invalid:
            raise ValueError(f"Unknown vibe(s): {', '.join(invalid)}")
        return v

    @field_validator("colors_like", "colors_avoid")
    @classmethod
    def _validate_colors(cls, v: list[str]) -> list[str]:
        invalid = [x for x in v if x not in COLORS]
        if invalid:
            raise ValueError(f"Unknown color(s): {', '.join(invalid)}")
        return v

    @field_validator("style_presentation")
    @classmethod
    def _validate_presentation(cls, v: str) -> str:
        norm = str(v or "gender neutral").strip().lower()
        if norm not in STYLE_PRESENTATIONS:
            raise ValueError(
                f"Unknown style presentation '{v}'. Choose from: {', '.join(STYLE_PRESENTATIONS)}"
            )
        return norm

    @field_validator("fit_tops", "fit_bottoms")
    @classmethod
    def _validate_fit(cls, v: str) -> str:
        if v not in FITS:
            raise ValueError(f"Unknown fit '{v}'. Choose from: {', '.join(FITS)}")
        return v


class WeatherData(BaseModel):
    """Trimmed 4-field weather payload plus fetched_at timestamp."""

    temp_f: float
    feels_like_f: float
    precip_probability: float = Field(ge=0, le=100)
    wind_mph: float = Field(ge=0)
    fetched_at: float


class WeatherRequirements(BaseModel):
    """Deterministic weather and formality requirements computed in plain code."""

    needs_outer_layer: bool
    needs_rain_protection: bool
    min_warmth: int = Field(ge=1, le=5)
    max_warmth: int = Field(ge=1, le=5)
    formality_level: int = Field(ge=1, le=5)
    notes: list[str] = Field(default_factory=list)


class ParsedOutfitItem(BaseModel):
    """Structured clothing item extracted from user's typed outfit text."""

    item: str
    category: Literal["top", "bottom", "outerwear", "shoes", "accessory"]
    color: Optional[str] = None
    warmth: int = Field(ge=1, le=5)
    formality: int = Field(ge=1, le=5)
    rain_ok: bool = False


class CalendarEvent(BaseModel):
    """Privacy-preserving calendar event (never stores description or attendee names)."""

    title: str
    start: str
    end: str
    location: Optional[str] = None
    inferred_activity: str = "other"


class OutfitRecommendation(BaseModel):
    """Final recommendation structure validated before returning to user."""

    piece_ids: list[str]
    description: str
    notes: list[str] = Field(default_factory=list)


def validate_location_input(name: str) -> str:
    cleaned = sanitize_text(name, 80)
    if not cleaned:
        raise ValidationError("Location cannot be empty.")
    return cleaned


def validate_coordinates(lat: float, lon: float) -> tuple[float, float]:
    if not (-90.0 <= float(lat) <= 90.0 and -180.0 <= float(lon) <= 180.0):
        raise ValidationError("Coordinates out of valid range.")
    return float(lat), float(lon)


def validate_datetime_input(
    value: str | dt.datetime, allow_mock_bypass: bool = True
) -> dt.datetime:
    if isinstance(value, str):
        try:
            parsed = dt.datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValidationError(f"Invalid datetime format: '{value}'") from exc
    elif isinstance(value, dt.datetime):
        parsed = value
    else:
        raise ValidationError("Datetime must be a datetime or ISO string.")

    if not (0 <= parsed.hour <= 23):
        raise ValidationError("Hour must be between 0 and 23.")

    weather_mode = os.getenv("OUTFIT_WEATHER_MODE", "live").lower()
    if allow_mock_bypass and weather_mode == "mock":
        return parsed

    now = dt.datetime.now()
    if not (now - dt.timedelta(days=1) <= parsed <= now + dt.timedelta(days=7)):
        raise ValidationError("Date/time must be within the next 7 days for live forecasts.")
    return parsed


def validate_ics_upload(filename: str, file_bytes: bytes) -> bytes:
    if not filename or not filename.lower().endswith(".ics"):
        raise ValidationError("Only .ics calendar files are allowed.")
    if not file_bytes:
        raise ValidationError("Uploaded .ics file is empty.")
    if len(file_bytes) > MAX_ICS_BYTES:
        raise ValidationError("Uploaded .ics file exceeds the 1 MB size limit.")
    return file_bytes


def validate_outfit_text_input(text: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        raise ValidationError("Please describe what you are wearing before submitting.")
    if len(raw) > 300:
        raise ValidationError("Outfit description is too long (max 300 characters).")
    cleaned = sanitize_text(raw, 300)
    if not cleaned:
        raise ValidationError("Outfit description contained no recognizable text.")
    return cleaned


def validate_recommendation(
    recommendation: OutfitRecommendation | dict[str, Any],
    requirements: WeatherRequirements | dict[str, Any],
    profile: UserProfile,
    shortlist: dict[str, list[dict[str, Any]]] | None = None,
    wardrobe_by_id: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    """Plain-code safety and constraint validator for final recommendations.

    Returns a list of violation messages (empty list means valid).
    """
    rec = (
        recommendation
        if isinstance(recommendation, OutfitRecommendation)
        else OutfitRecommendation(**recommendation)
    )
    req = (
        requirements
        if isinstance(requirements, WeatherRequirements)
        else WeatherRequirements(**requirements)
    )

    if wardrobe_by_id is None:
        wardrobe_path = Path(__file__).resolve().parent.parent / "data" / "wardrobe_pieces.json"
        with wardrobe_path.open("r", encoding="utf-8") as f:
            wardrobe_by_id = {p["id"]: p for p in json.load(f)}

    problems: list[str] = []
    if not rec.piece_ids:
        problems.append("Recommendation must include wardrobe piece IDs.")
        return problems

    allowed_ids: set[str] | None = None
    if shortlist is not None:
        allowed_ids = {p["id"] for pieces in shortlist.values() for p in pieces}

    chosen: list[dict[str, Any]] = []
    for pid in rec.piece_ids:
        piece = wardrobe_by_id.get(pid)
        if piece is None:
            problems.append(f"Unknown piece id '{pid}'.")
            continue
        if allowed_ids is not None and pid not in allowed_ids:
            problems.append(f"Piece '{pid}' was not in the shortlisted pieces.")
        chosen.append(piece)

    if problems:
        return problems

    cats = [p["category"] for p in chosen]
    required_cats = ["top", "bottom", "shoes"]
    if req.needs_outer_layer:
        required_cats.append("outerwear")

    for cat in required_cats:
        if cat not in cats:
            problems.append(f"Missing required category: {cat}.")

    if len(cats) != len(set(cats)):
        problems.append("At most one piece per category is allowed.")

    avoid_colors = set(profile.colors_avoid)
    wont_wear = [w.lower() for w in profile.wont_wear]

    for piece in chosen:
        bad_colors = set(piece["colors"]) & avoid_colors
        if bad_colors:
            problems.append(
                f"'{piece['name']}' includes avoided color(s): {', '.join(sorted(bad_colors))}."
            )
        for term in wont_wear:
            if term and term in piece["name"].lower():
                problems.append(f"'{piece['name']}' violates won't-wear item '{term}'.")

    if req.needs_outer_layer:
        outer = [p for p in chosen if p["category"] == "outerwear"]
        if outer and outer[0]["warmth"] < req.min_warmth:
            problems.append(
                f"Outer layer '{outer[0]['name']}' warmth ({outer[0]['warmth']}) is below required {req.min_warmth}."
            )

    if req.needs_rain_protection:
        rain_checked = [p for p in chosen if p["category"] in ("outerwear", "shoes")]
        for piece in rain_checked:
            if not (set(piece["weather_ok"]) & {"rain", "light_rain"}):
                problems.append(
                    f"'{piece['name']}' is not rated for rain when rain protection is required."
                )

    if contains_body_comment(rec.description):
        problems.append("Tone rule violation: feedback must discuss clothes, weather, and occasion only.")

    return problems


def validate_review_output(text: str) -> list[str]:
    """Validate Mode C review output against tone and non-empty rules."""
    problems: list[str] = []
    if not (text or "").strip():
        problems.append("Review output cannot be empty.")
    if contains_body_comment(text):
        problems.append("Tone rule violation: feedback must discuss clothes, weather, and occasion only.")
    return problems
