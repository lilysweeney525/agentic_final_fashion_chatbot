"""Survey and profile management (session-ready JSON and optional local profile.json)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent.validators import UserProfile

DEFAULT_PROFILE_PATH = Path(__file__).resolve().parent.parent / "profile.json"
SAMPLE_PROFILES_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_profiles.json"


def build_profile_from_survey(
    brands: list[str],
    other_brand: str = "",
    vibes: list[str] | None = None,
    fit_tops: str = "mix",
    fit_bottoms: str = "mix",
    colors_like: list[str] | None = None,
    colors_avoid: list[str] | None = None,
    wont_wear_text: str = "",
    style_presentation: str = "gender neutral",
) -> UserProfile:
    """Construct and validate a UserProfile from survey inputs."""
    combined_brands = list(brands)
    if other_brand and other_brand.strip():
        combined_brands.append(other_brand.strip())
    wont_wear = [tag.strip() for tag in wont_wear_text.split(",") if tag.strip()]
    return UserProfile(
        style_presentation=style_presentation,
        brands=combined_brands,
        vibes=list(vibes or []),
        fit_tops=fit_tops,
        fit_bottoms=fit_bottoms,
        colors_like=list(colors_like or []),
        colors_avoid=list(colors_avoid or []),
        wont_wear=wont_wear,
    )


def save_profile_json(profile: UserProfile, path: Path = DEFAULT_PROFILE_PATH) -> Path:
    """Save validated profile JSON locally (gitignored)."""
    path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_profile_json(path: Path = DEFAULT_PROFILE_PATH) -> UserProfile | None:
    """Load validated profile JSON if present."""
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return UserProfile(**data)


def load_sample_profiles() -> dict[str, UserProfile]:
    """Load the 3 sample profiles from data/sample_profiles.json."""
    raw: dict[str, Any] = json.loads(SAMPLE_PROFILES_PATH.read_text(encoding="utf-8"))
    return {k: UserProfile(**v) for k, v in raw.items()}
