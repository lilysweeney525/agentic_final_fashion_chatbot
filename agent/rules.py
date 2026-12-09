"""Deterministic weather rules and wardrobe piece selection (plain code only)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent.validators import UserProfile, WeatherData, WeatherRequirements

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

ACTIVITY_FORMALITY: dict[str, int] = {
    "class": 2,
    "gym": 1,
    "interview": 5,
    "job fair": 4,
    "date night": 4,
    "celebration": 4,
    "casual hangout": 2,
    "other": 2,
}


def load_json(filename: str) -> Any:
    with (DATA_DIR / filename).open("r", encoding="utf-8") as f:
        return json.load(f)


def apply_weather_rules(
    weather: WeatherData | dict[str, Any],
    activity: str,
    outdoor_exposure: bool = True,
) -> WeatherRequirements:
    """Convert raw weather fields into hard clothing requirements using plain code."""
    w = weather.model_dump() if isinstance(weather, WeatherData) else dict(weather)
    feels = float(w["feels_like_f"])
    temp = float(w["temp_f"])
    wind = float(w["wind_mph"])
    precip = float(w["precip_probability"])

    if feels <= 25:
        min_warmth, max_warmth = 5, 5
    elif feels <= 40:
        min_warmth, max_warmth = 4, 5
    elif feels <= 55:
        min_warmth, max_warmth = 3, 4
    elif feels <= 70:
        min_warmth, max_warmth = 2, 3
    else:
        min_warmth, max_warmth = 1, 2

    needs_rain = precip >= 40 and outdoor_exposure
    needs_outer = feels <= 55 or needs_rain or wind >= 18

    notes: list[str] = []
    if wind >= 15 or (temp - feels) >= 5:
        notes.append(f"Windy ({round(wind)} mph): wind chill makes it feel like {round(feels)}°F.")
    if precip >= 40 and outdoor_exposure:
        notes.append(f"Rain expected ({round(precip)}% chance): waterproof/rain-ready outerwear and shoes required.")
    elif precip >= 40 and not outdoor_exposure:
        notes.append(f"Rain forecast ({round(precip)}%), but event is indoors with minimal outdoor exposure.")

    norm_act = activity.lower().strip() if activity else "other"
    if norm_act not in ACTIVITY_FORMALITY or norm_act == "other":
        notes.append("Activity is 'other'/unspecified: applying general versatile dress guidance.")
        formality = ACTIVITY_FORMALITY["other"]
    else:
        formality = ACTIVITY_FORMALITY[norm_act]

    return WeatherRequirements(
        needs_outer_layer=needs_outer,
        needs_rain_protection=needs_rain,
        min_warmth=min_warmth,
        max_warmth=max_warmth,
        formality_level=formality,
        notes=notes,
    )


def _passes_hard_constraints(
    piece: dict[str, Any],
    req: WeatherRequirements,
    avoid_colors: set[str],
    wont_wear: list[str],
    style_presentation: str = "gender neutral",
) -> bool:
    """Weather, warmth, rain, presentation, and user exclusions are NEVER relaxed."""
    allowed_pres = piece.get("presentation")
    if allowed_pres and style_presentation not in allowed_pres:
        return False
    name_l = piece["name"].lower()
    if style_presentation == "female" and "chino" in name_l:
        return False
    if set(piece["colors"]) & avoid_colors:
        return False
    if any(term in name_l for term in wont_wear if term):
        return False

    cat = piece["category"]
    if req.needs_rain_protection and cat in ("outerwear", "shoes"):
        if not (set(piece["weather_ok"]) & {"rain", "light_rain"}):
            return False

    need = req.min_warmth
    if cat == "outerwear":
        return piece["warmth"] >= need
    if cat in ("top", "bottom"):
        lower_bound = max(1, need - (2 if req.needs_outer_layer else 0))
        upper_bound = min(5, req.max_warmth + 1)
        return lower_bound <= piece["warmth"] <= upper_bound
    if cat == "shoes":
        return piece["warmth"] >= max(1, need - 2)
    # accessory
    return True


def _score_piece(
    piece: dict[str, Any],
    req: WeatherRequirements,
    explicit_vibes: set[str],
    brand_vibes: set[str],
    like_colors: set[str],
    fit_prefs: dict[str, str],
    activity: str,
) -> float:
    score = 0.0
    p_vibes = set(piece["vibes"])
    score += 3.0 * len(explicit_vibes & p_vibes)
    score += 1.5 * len(brand_vibes & p_vibes)
    score += 1.5 * len(like_colors & set(piece["colors"]))

    cat = piece["category"]
    desired_fit = fit_prefs.get(cat, "mix")
    if desired_fit != "mix" and piece.get("fit") == desired_fit:
        score += 2.5

    # Closer formality is better
    score -= 1.2 * abs(piece["formality"] - req.formality_level)

    if activity == "gym" and "athletic" in p_vibes:
        score += 3.0
    if req.needs_rain_protection and "rain" in piece["weather_ok"]:
        score += 2.0
    if cat == "accessory":
        if req.needs_rain_protection and "umbrella" in piece["name"]:
            score += 5.0
        elif req.min_warmth >= 4 and ("scarf" in piece["name"] or "beanie" in piece["name"]):
            score += 4.0
        elif req.min_warmth <= 2 and "sunglasses" in piece["name"]:
            score += 2.0
    return score


def select_pieces(
    requirements: WeatherRequirements | dict[str, Any],
    profile: UserProfile,
    activity: str = "other",
    wardrobe: list[dict[str, Any]] | None = None,
    brand_style_map: dict[str, list[str]] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    """Filter wardrobe by hard constraints, relax soft preferences in order if needed, and rank top 3/category."""
    req = (
        requirements
        if isinstance(requirements, WeatherRequirements)
        else WeatherRequirements(**requirements)
    )
    pieces = wardrobe if wardrobe is not None else load_json("wardrobe_pieces.json")
    brand_map = brand_style_map if brand_style_map is not None else load_json("brand_style_map.json")

    avoid_colors = set(profile.colors_avoid)
    like_colors = set(profile.colors_like)
    wont_wear = [w.lower() for w in profile.wont_wear]
    explicit_vibes = set(profile.vibes)
    brand_vibes = {v for b in profile.brands for v in brand_map.get(b.lower(), [])}
    fit_prefs = {"top": profile.fit_tops, "bottom": profile.fit_bottoms}

    categories = ["top", "bottom", "shoes", "accessory"]
    if req.needs_outer_layer:
        categories.insert(2, "outerwear")

    shortlist: dict[str, list[dict[str, Any]]] = {}
    notes: list[str] = list(req.notes)
    relaxations_used: set[str] = set()

    # Tiers: (formality_tol, require_brand_or_vibe, require_explicit_vibe, require_fit)
    tiers = [
        ("strict", 1, True, True, True),
        ("brand", 1, False, True, True),
        ("vibe", 1, False, False, True),
        ("fit", 1, False, False, False),
        ("formality_2", 2, False, False, False),
        ("formality_3", 3, False, False, False),
    ]

    for cat in categories:
        hard_pool = [
            p
            for p in pieces
            if p["category"] == cat
            and _passes_hard_constraints(p, req, avoid_colors, wont_wear, profile.style_presentation)
        ]

        chosen_pool: list[dict[str, Any]] = []
        for tier_name, form_tol, req_brand, req_vibe, req_fit in tiers:
            desired_fit = fit_prefs.get(cat, "mix")
            cand = []
            for p in hard_pool:
                if abs(p["formality"] - req.formality_level) > form_tol:
                    continue
                p_vibes = set(p["vibes"])
                if req_brand and brand_vibes and not (brand_vibes & p_vibes) and not (explicit_vibes & p_vibes):
                    continue
                if req_vibe and explicit_vibes and not (explicit_vibes & p_vibes):
                    continue
                if req_fit and cat in ("top", "bottom") and desired_fit != "mix":
                    if p.get("fit") != desired_fit:
                        continue
                cand.append(p)
            if cand:
                if tier_name != "strict":
                    relaxations_used.add(tier_name)
                chosen_pool = cand
                break

        if not chosen_pool:
            chosen_pool = hard_pool

        ranked = sorted(
            chosen_pool,
            key=lambda p: -_score_piece(
                p, req, explicit_vibes, brand_vibes, like_colors, fit_prefs, activity
            ),
        )[:3]

        shortlist[cat] = [
            {
                "id": p["id"],
                "category": p["category"],
                "name": p["name"],
                "colors": p["colors"],
                "warmth": p["warmth"],
                "formality": p["formality"],
                "fit": p.get("fit", "mix"),
                "vibes": p["vibes"],
            }
            for p in ranked
        ]

    # Visible decision notes
    if req.needs_outer_layer and profile.fit_tops == "cropped":
        if any(p.get("fit") == "cropped" for p in shortlist.get("top", [])):
            notes.append(
                "Kept your cropped top preference for the cold weather and added a required warm outer layer."
            )

    if req.formality_level >= 4 and (explicit_vibes & {"streetwear", "athletic", "cozy", "edgy"}):
        notes.append(
            f"Activity formality for '{activity}' (level {req.formality_level}) took priority over casual vibes."
        )

    if "brand" in relaxations_used:
        notes.append("Relaxed brand-inferred style preference first to match weather and occasion.")
    if "vibe" in relaxations_used:
        notes.append("Relaxed vibe preference to satisfy weather and formality requirements.")
    if "fit" in relaxations_used:
        notes.append("Relaxed fit preference while keeping weather protection and exclusions intact.")
    if "formality_2" in relaxations_used or "formality_3" in relaxations_used:
        notes.append("Loosened formality match slightly to satisfy hard weather and exclusion constraints.")

    return shortlist, notes
