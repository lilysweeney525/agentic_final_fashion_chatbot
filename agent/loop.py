"""ReAct loop, context-managed state view, policies, and safeguard enforcement."""
from __future__ import annotations

import datetime as dt
import json
import os
from typing import Any, Protocol

from agent.prompts import REACT_SYSTEM_PROMPT
from agent.rules import ACTIVITY_FORMALITY, apply_weather_rules, select_pieces
from agent.tools import (
    MODE_TOOLS,
    TOOL_DEFINITIONS,
    ToolExecutionError,
    geocode_location,
    get_dress_guidance,
    get_weather,
    load_wardrobe_by_id,
    parse_calendar,
    parse_outfit_text,
)
from agent.validators import (
    MAX_ITERS,
    MAX_TOOL_CALLS,
    OutfitRecommendation,
    UserProfile,
    ValidationError,
    sanitize_text,
    validate_datetime_input,
    validate_recommendation,
    validate_review_output,
)


class Policy(Protocol):
    def next_step(self, view: dict[str, Any], obs: Any) -> dict[str, Any]:
        """Return {'thought': str, 'calls': [{'name': str, 'args': dict}]}."""


def build_model_view(state: dict[str, Any]) -> dict[str, Any]:
    """Context management (Section 6): expose only the fields needed for the current step.

    - Never passes raw profile, raw typed outfit text, or raw .ics contents/descriptions.
    - Weather step receives zero profile fields.
    - Trims weather to 4 fields; keeps only top 2-3 shortlisted pieces per category.
    """
    view: dict[str, Any] = {
        "mode": state["mode"],
        "activity": state["activity"],
        "location": state.get("location") or state["_location_query"],
        "target_time": state["_datetime_iso"],
        "has_coordinates": state.get("_coords") is not None,
        "warnings": list(state.get("warnings", [])),
        "tool_call_count": state.get("tool_call_count", 0),
    }
    if state.get("events"):
        view["events"] = [
            {
                "title": e["title"],
                "start": e["start"],
                "end": e["end"],
                "location": e.get("location"),
                "inferred_activity": e.get("inferred_activity"),
            }
            for e in state["events"]
        ]
    if state.get("weather") is not None:
        w = state["weather"]
        view["weather"] = {
            "temp_f": w["temp_f"],
            "feels_like_f": w["feels_like_f"],
            "precip_probability": w["precip_probability"],
            "wind_mph": w["wind_mph"],
        }
    if state.get("event_weather"):
        view["event_weather"] = state["event_weather"]
    if state.get("requirements") is not None:
        view["requirements"] = state["requirements"]
    if state.get("dress_guidance") is not None:
        view["dress_guidance"] = state["dress_guidance"]
    if state.get("outfit_items") is not None:
        view["outfit_items"] = state["outfit_items"]
    if state.get("shortlisted_pieces") is not None:
        view["shortlisted_pieces"] = state["shortlisted_pieces"]
        # Profile scoping: outfit/calendar/review get only vibe & fit hints (never raw profile/brands/avoid)
        prof: UserProfile = state["_profile"]
        view["style_hint"] = {
            "style_presentation": prof.style_presentation,
            "vibes": prof.vibes,
            "fit_tops": prof.fit_tops,
            "fit_bottoms": prof.fit_bottoms,
        }
    elif state["mode"] == "review" and state.get("outfit_items") is not None:
        prof = state["_profile"]
        view["style_hint"] = {
            "style_presentation": prof.style_presentation,
            "vibes": prof.vibes,
            "fit_tops": prof.fit_tops,
            "fit_bottoms": prof.fit_bottoms,
        }
    return view


class LLMPolicy:
    """Anthropic tool-calling policy receiving only {state, last_observation}."""

    def __init__(self) -> None:
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = os.getenv("OUTFIT_MODEL", "claude-sonnet-4-5")

    def next_step(self, view: dict[str, Any], obs: Any) -> dict[str, Any]:
        tools = [TOOL_DEFINITIONS[name] for name in MODE_TOOLS[view["mode"]]]
        payload = json.dumps({"state": view, "last_observation": obs})
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=900,
            system=REACT_SYSTEM_PROMPT,
            tools=tools,
            messages=[{"role": "user", "content": payload}],
        )
        thoughts = [b.text.strip() for b in msg.content if b.type == "text" and b.text.strip()]
        calls = [
            {"name": b.name, "args": dict(b.input or {})}
            for b in msg.content
            if b.type == "tool_use"
        ]
        return {"thought": " ".join(thoughts), "calls": calls}


class OpenRouterPolicy:
    """Tool-calling policy via OpenRouter's OpenAI-compatible API."""

    def __init__(self) -> None:
        from openai import OpenAI

        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ["OPENROUTER_API_KEY"],
        )
        self.model = os.getenv("OUTFIT_MODEL") or "anthropic/claude-sonnet-5.5"

    def next_step(self, view: dict[str, Any], obs: Any) -> dict[str, Any]:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": TOOL_DEFINITIONS[n]["name"],
                    "description": TOOL_DEFINITIONS[n]["description"],
                    "parameters": TOOL_DEFINITIONS[n]["input_schema"],
                },
            }
            for n in MODE_TOOLS[view["mode"]]
        ]
        resp = self.client.chat.completions.create(
            model=self.model,
            max_tokens=2500,
            tools=tools,
            messages=[
                {"role": "system", "content": REACT_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps({"state": view, "last_observation": obs})},
            ],
        )
        m = resp.choices[0].message
        calls = []
        for tc in m.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append({"name": tc.function.name, "args": args})
        return {"thought": (m.content or "").strip(), "calls": calls}

class OfflinePolicy:
    """Deterministic ReAct policy so demos and tests run reproducibly without an API key."""

    def __init__(self, target_dt_iso: str | None = None) -> None:
        self._target_dt_iso = target_dt_iso

    def _pick_outfit_options(self, view: dict[str, Any]) -> tuple[list[str], str]:
        sl = view["shortlisted_pieces"]
        w = view["weather"]
        req = view["requirements"]
        guidance = view.get("dress_guidance") or {}

        cats = ["top", "bottom"] + (["outerwear"] if req["needs_outer_layer"] else []) + ["shoes", "accessory"]
        primary = [sl[c][0] for c in cats if sl.get(c)]
        primary_ids = [p["id"] for p in primary if p["category"] != "accessory" or req["needs_rain_protection"] or req["min_warmth"] >= 4]
        # Ensure at least top, bottom, shoes (+ outerwear if required)
        core_ids = [sl[c][0]["id"] for c in ["top", "bottom"] + (["outerwear"] if req["needs_outer_layer"] else []) + ["shoes"] if sl.get(c)]
        if sl.get("accessory") and (req["needs_rain_protection"] or req["min_warmth"] >= 4):
            core_ids.append(sl["accessory"][0]["id"])

        alt_pieces = []
        for c in cats:
            opts = sl.get(c, [])
            if len(opts) > 1:
                alt_pieces.append(opts[1]["name"])
            elif opts:
                alt_pieces.append(opts[0]["name"])

        reasons = []
        if req["needs_outer_layer"]:
            reasons.append("an outer layer is required")
        if req["needs_rain_protection"]:
            reasons.append("rain-ready outerwear and shoes are included")
        reason_str = f" ({', '.join(reasons)})" if reasons else ""

        lines = [
            f"Weather at {view['location']}: {w['temp_f']}°F (feels like {w['feels_like_f']}°F), "
            f"{w['precip_probability']}% rain, {w['wind_mph']} mph wind{reason_str}.",
            "Look 1 (Primary Silhouette): Anchor the look with "
            + ", ".join(p["name"] for p in primary[:2])
            + (", layered with " + ", ".join(p["name"] for p in primary[2:]) if len(primary) > 2 else "")
            + " for a cohesive, weather-ready finish.",
        ]
        if alt_pieces:
            lines.append("Look 2 (Styled Alternate): Try " + ", ".join(alt_pieces) + " for a fresh palette variation.")
        if guidance.get("fallback_used"):
            lines.append(f"Note: {guidance.get('summary', 'Using general versatile guidance for this activity.')}")
        if req.get("notes"):
            lines.append("Adaptations: " + " ".join(req["notes"]))
        return core_ids, "\n".join(lines)

    def _build_review(self, view: dict[str, Any]) -> str:
        w = view["weather"]
        req = view["requirements"]
        items = view["outfit_items"]["items"]
        sl = view["shortlisted_pieces"]

        cats_worn = {i["category"] for i in items}
        tips: list[str] = []

        if req["needs_outer_layer"] and "outerwear" not in cats_worn and sl.get("outerwear"):
            tips.append(
                f"Add a {sl['outerwear'][0]['name']} — it feels like {w['feels_like_f']}°F out."
            )
        shoes = [i for i in items if i["category"] == "shoes"]
        if req["needs_rain_protection"] and shoes and not all(i["rain_ok"] for i in shoes) and sl.get("shoes"):
            tips.append(
                f"Swap your shoes for {sl['shoes'][0]['name']} because rain probability is {w['precip_probability']}%."
            )
        if req["needs_rain_protection"] and "outerwear" in cats_worn:
            outer_worn = [i for i in items if i["category"] == "outerwear"]
            if outer_worn and not all(i["rain_ok"] for i in outer_worn) and sl.get("outerwear"):
                tips.append(
                    f"Swap your outerwear for {sl['outerwear'][0]['name']} for waterproof coverage."
                )
        avg_formality = sum(i["formality"] for i in items) / max(1, len(items))
        if abs(avg_formality - req["formality_level"]) >= 1.5 and sl.get("top") and sl.get("bottom"):
            tips.append(
                f"For {view['activity']} (formality {req['formality_level']}/5), consider swapping to "
                f"{sl['top'][0]['name']} with {sl['bottom'][0]['name']}."
            )

        summary = (
            f"Outfit check for {view['activity']} at {w['temp_f']}°F "
            f"(feels like {w['feels_like_f']}°F, {w['precip_probability']}% rain): "
        )
        if not tips:
            return summary + "Your outfit matches the weather and occasion well."
        return summary + " ".join(tips)

    def _build_calendar_plan(self, view: dict[str, Any]) -> tuple[list[str], str]:
        sl = view["shortlisted_pieces"]
        req = view["requirements"]
        events = view.get("events", [])
        ew = view.get("event_weather", [])

        cats = ["top", "bottom"] + (["outerwear"] if req["needs_outer_layer"] else []) + ["shoes"]
        core_ids = [sl[c][0]["id"] for c in cats if sl.get(c)]
        if sl.get("accessory") and (req["needs_rain_protection"] or req["min_warmth"] >= 4):
            core_ids.append(sl["accessory"][0]["id"])

        temps = [item["weather"]["temp_f"] for item in ew] if ew else [view["weather"]["temp_f"]]
        swing = max(temps) - min(temps) if temps else 0

        parts = [f"Day plan for {view['location']} ({len(events)} events):"]
        for item in ew:
            ev = item["event"]
            w = item["weather"]
            parts.append(
                f"- {ev['start'][11:16]} {ev['title']} ({ev['inferred_activity']}): "
                f"{w['temp_f']}°F (feels {w['feels_like_f']}°F), {w['precip_probability']}% rain."
            )
        if swing >= 15:
            parts.append(
                f"Large temperature swing ({round(swing)}°F across the day): wear a removable layering system "
                f"with {sl['top'][0]['name']} under {sl['outerwear'][0]['name']}."
                if sl.get("outerwear") and sl.get("top")
                else f"Large temperature swing ({round(swing)}°F): dress in removable layers."
            )
        if req.get("notes"):
            parts.append("Weather & transition notes: " + " ".join(req["notes"]))
        chosen_names = [sl[c][0]["name"] for c in cats if sl.get(c)]
        parts.append("Recommended layered outfit: " + ", ".join(chosen_names) + ".")
        return core_ids, "\n".join(parts)

    def next_step(self, view: dict[str, Any], obs: Any) -> dict[str, Any]:
        mode = view["mode"]

        if mode == "calendar":
            if "events" not in view:
                return {
                    "thought": "First I will parse the uploaded .ics calendar into sanitized events.",
                    "calls": [{"name": "parse_calendar", "args": {}}],
                }
            if not view.get("has_coordinates"):
                return {
                    "thought": "Next I will geocode the location to get coordinates for the forecast.",
                    "calls": [{"name": "geocode_location", "args": {"name": view["location"]}}],
                }
            if "weather" not in view:
                events = view["events"]
                # Pick up to 3 representative event hours so total tool calls stay <= 8
                if len(events) <= 3:
                    chosen_events = events
                else:
                    chosen_events = [events[0], events[len(events) // 2], events[-1]]
                calls = [
                    {
                        "name": "get_weather",
                        "args": {"datetime_iso": ev["start"], "event_title": ev["title"]},
                    }
                    for ev in chosen_events
                ]
                return {
                    "thought": f"I will fetch hourly forecasts for {len(calls)} key event time(s) to check rain exposure and temperature swings.",
                    "calls": calls,
                }
            if "requirements" not in view:
                events = view["events"]
                max_act = max(
                    (e["inferred_activity"] for e in events),
                    key=lambda a: ACTIVITY_FORMALITY.get(a, 2),
                )
                locs = {e.get("location") for e in events if e.get("location")}
                outdoor = len(locs) > 1 or any("walk" in e["title"].lower() for e in events)
                return {
                    "thought": "I will compute day-wide warmth, rain, and peak formality requirements in code.",
                    "calls": [
                        {
                            "name": "apply_weather_rules",
                            "args": {"activity": max_act, "outdoor_exposure": outdoor},
                        }
                    ],
                }
            if "shortlisted_pieces" not in view:
                return {
                    "thought": "Now I will filter and rank wardrobe pieces for the day's layering and formality needs.",
                    "calls": [{"name": "select_pieces", "args": {"activity": view["activity"]}}],
                }
            ids, desc = self._build_calendar_plan(view)
            return {
                "thought": "I have the event forecasts and shortlist, so I will submit the layered day outfit plan.",
                "calls": [{"name": "submit_calendar_plan", "args": {"piece_ids": ids, "description": desc}}],
            }

        # Mode A (outfit) and Mode C (review)
        if not view.get("has_coordinates") and "weather" not in view:
            return {
                "thought": "First I will geocode the requested location into coordinates.",
                "calls": [{"name": "geocode_location", "args": {"name": view["location"]}}],
            }
        if "weather" not in view:
            return {
                "thought": "Next I will fetch the trimmed hourly forecast for the target time.",
                "calls": [{"name": "get_weather", "args": {"datetime_iso": self._target_dt_iso or ""}}],
            }
        if "requirements" not in view:
            return {
                "thought": "I will run deterministic weather rules to translate the forecast into warmth and rain requirements.",
                "calls": [{"name": "apply_weather_rules", "args": {"activity": view["activity"]}}],
            }
        if mode == "review":
            if "outfit_items" not in view:
                return {
                    "thought": "I will parse the user's typed outfit description into structured items.",
                    "calls": [{"name": "parse_outfit_text", "args": {}}],
                }
            if view["outfit_items"].get("is_vague"):
                missing = ", ".join(view["outfit_items"].get("missing_core", [])) or "top, bottom, and shoes"
                return {
                    "thought": "The typed outfit description is too vague to evaluate accurately, so I will ask for clarification.",
                    "calls": [
                        {
                            "name": "ask_clarification",
                            "args": {
                                "question": f"Could you share a bit more detail about what you're wearing (including {missing}) so I can give specific swaps?"
                            },
                        }
                    ],
                }
        if "dress_guidance" not in view or "shortlisted_pieces" not in view:
            calls = []
            if "dress_guidance" not in view:
                calls.append({"name": "get_dress_guidance", "args": {"activity": view["activity"]}})
            if "shortlisted_pieces" not in view:
                calls.append({"name": "select_pieces", "args": {"activity": view["activity"]}})
            return {
                "thought": "I will look up activity dress guidance and shortlist the top matching wardrobe pieces.",
                "calls": calls,
            }

        if mode == "review":
            desc = self._build_review(view)
            return {
                "thought": "I will submit specific weather- and occasion-based swap suggestions using the shortlist.",
                "calls": [{"name": "submit_review", "args": {"description": desc}}],
            }

        ids, desc = self._pick_outfit_options(view)
        return {
            "thought": "I have the shortlisted pieces and rules, so I will submit the text outfit recommendations.",
            "calls": [{"name": "submit_outfit", "args": {"piece_ids": ids, "description": desc}}],
        }


def default_policy(target_dt_iso: str | None = None) -> Policy:
    if os.getenv("OUTFIT_OFFLINE") != "1":
        if os.getenv("OPENROUTER_API_KEY"):
            return OpenRouterPolicy()
        if os.getenv("ANTHROPIC_API_KEY"):
            return LLMPolicy()
    return OfflinePolicy(target_dt_iso=target_dt_iso)


def _best_partial_result(state: dict[str, Any]) -> str:
    parts = ["Partial result before hitting step/tool-call cap:"]
    if state.get("weather"):
        w = state["weather"]
        parts.append(
            f"- Weather: {w['temp_f']}°F (feels {w['feels_like_f']}°F), "
            f"{w['precip_probability']}% rain, {w['wind_mph']} mph wind."
        )
    if state.get("requirements"):
        r = state["requirements"]
        parts.append(
            f"- Requirements: warmth {r['min_warmth']}-{r['max_warmth']}, "
            f"outer layer={'yes' if r['needs_outer_layer'] else 'no'}, "
            f"rain protection={'yes' if r['needs_rain_protection'] else 'no'}."
        )
    if state.get("shortlisted_pieces"):
        picks = [
            items[0]["name"]
            for items in state["shortlisted_pieces"].values()
            if items
        ]
        parts.append("- Top shortlisted pieces so far: " + ", ".join(picks) + ".")
    return "\n".join(parts)


def run_agent(
    mode: str,
    activity: str,
    location: str,
    when: dt.datetime | str | None,
    profile: UserProfile,
    outfit_text: str = "",
    ics_bytes: bytes | None = None,
    ics_filename: str = "schedule.ics",
    policy: Policy | None = None,
) -> dict[str, Any]:
    """Run the ReAct loop for Mode A (outfit), Mode B (calendar), or Mode C (review)."""
    res: dict[str, Any] = {
        "ok": False,
        "mode": mode,
        "text": "",
        "pieces": [],
        "message": "",
        "needs_clarification": False,
        "safeguards": [],
        "trace": [],
        "notes": [],
        "partial_text": "",
    }

    # Input validation before any external API call (Safeguard 4)
    try:
        if mode not in ("outfit", "calendar", "review"):
            raise ValidationError(f"Unsupported mode '{mode}'.")
        norm_act = sanitize_text(activity or "other", 40).lower() or "other"
        if norm_act not in ACTIVITY_FORMALITY:
            norm_act = "other"
        clean_loc = sanitize_text(location or "Villanova, PA", 80)
        if not clean_loc:
            raise ValidationError("Location cannot be empty.")

        if when is None:
            target_dt = dt.datetime.now().replace(minute=0, second=0, microsecond=0)
        else:
            target_dt = validate_datetime_input(when)
        target_iso = target_dt.isoformat()

        if mode == "review":
            if not (outfit_text or "").strip():
                raise ValidationError("Please type what you're wearing for outfit review.")
            if len(outfit_text) > 300:
                raise ValidationError("Outfit description exceeds 300 characters.")
        if mode == "calendar" and not ics_bytes:
            raise ValidationError("Please upload a .ics calendar file for calendar mode.")
    except ValidationError as exc:
        res["safeguards"].append(f"Input validation: {exc}")
        res["message"] = f"Can't continue: {exc}"
        return res

    policy = policy or default_policy(target_dt_iso=target_iso)
    state: dict[str, Any] = {
        "mode": mode,
        "activity": norm_act,
        "location": clean_loc,
        "_location_query": clean_loc,
        "_datetime_iso": target_iso,
        "_profile": profile,
        "_outfit_text": outfit_text,
        "_ics_bytes": ics_bytes,
        "_ics_filename": ics_filename,
        "_coords": None,
        "weather": None,
        "requirements": None,
        "shortlisted_pieces": None,
        "outfit_items": None,
        "warnings": [],
        "tool_call_count": 0,
    }

    obs: Any = None
    retried = False
    wardrobe_by_id = load_wardrobe_by_id()

    for step in range(MAX_ITERS):
        view = build_model_view(state)
        fields_sent = list(view.keys())
        decision = policy.next_step(view, obs)
        thought = sanitize_text(decision.get("thought", ""), 300)
        calls = decision.get("calls") or []

        if not calls:
            entry = {
                "step": step + 1,
                "fields_sent_to_model": fields_sent,
                "thought": thought,
                "action": None,
                "args": {},
                "observation": "No tool called; instructed model to invoke a tool.",
            }
            res["trace"].append(entry)
            obs = {"error": "Respond by calling one of the allowed tools."}
            continue

        step_observations: list[Any] = []
        for call in calls:
            if state["tool_call_count"] >= MAX_TOOL_CALLS:
                res["safeguards"].append("Loop/call cap: reached max 8 tool calls.")
                res["partial_text"] = _best_partial_result(state)
                res["message"] = "Stopped: reached maximum tool-call limit (8). Returning best partial result."
                return res

            tool_name = call.get("name", "")
            args = dict(call.get("args") or {})
            state["tool_call_count"] += 1

            entry = {
                "step": step + 1,
                "fields_sent_to_model": fields_sent,
                "thought": thought,
                "action": tool_name,
                "args": args,
                "observation": None,
            }
            res["trace"].append(entry)

            try:
                if tool_name == "geocode_location":
                    loc_res = geocode_location(args.get("name") or state["_location_query"])
                    state["_coords"] = (loc_res["lat"], loc_res["lon"])
                    state["location"] = loc_res["name"]
                    result_obs: Any = loc_res

                elif tool_name == "get_weather":
                    if state["_coords"] is None:
                        loc_res = geocode_location(state["_location_query"])
                        state["_coords"] = (loc_res["lat"], loc_res["lon"])
                        state["location"] = loc_res["name"]
                    lat, lon = state["_coords"]
                    dt_iso = args.get("datetime_iso") or state["_datetime_iso"]
                    w = get_weather(lat, lon, dt_iso)
                    if state["mode"] == "calendar" and state.get("events"):
                        ew_list = state.setdefault("event_weather", [])
                        matching_ev = next(
                            (e for e in state["events"] if e["start"] == dt_iso),
                            {"title": args.get("event_title", "Event"), "start": dt_iso, "inferred_activity": state["activity"]},
                        )
                        ew_list.append({"event": matching_ev, "weather": w})
                        # Keep state["weather"] as the coldest/rainiest summary across events
                        if state["weather"] is None:
                            state["weather"] = w
                        else:
                            cur = state["weather"]
                            state["weather"] = {
                                "temp_f": min(cur["temp_f"], w["temp_f"]),
                                "feels_like_f": min(cur["feels_like_f"], w["feels_like_f"]),
                                "precip_probability": max(cur["precip_probability"], w["precip_probability"]),
                                "wind_mph": max(cur["wind_mph"], w["wind_mph"]),
                                "fetched_at": min(cur["fetched_at"], w["fetched_at"]),
                            }
                    else:
                        state["weather"] = w
                    result_obs = {
                        "temp_f": w["temp_f"],
                        "feels_like_f": w["feels_like_f"],
                        "precip_probability": w["precip_probability"],
                        "wind_mph": w["wind_mph"],
                    }

                elif tool_name == "parse_calendar":
                    events = parse_calendar(state["_ics_bytes"], state["_ics_filename"])
                    state["events"] = events
                    # Highest formality event becomes baseline activity
                    peak_act = max(
                        (e["inferred_activity"] for e in events),
                        key=lambda a: ACTIVITY_FORMALITY.get(a, 2),
                    )
                    state["activity"] = peak_act
                    result_obs = events

                elif tool_name == "apply_weather_rules":
                    if state["weather"] is None:
                        raise ToolExecutionError("Fetch weather before applying weather rules.")
                    act = args.get("activity") or state["activity"]
                    outdoor = bool(args.get("outdoor_exposure", True))
                    req = apply_weather_rules(state["weather"], act, outdoor_exposure=outdoor)
                    # Add temperature-swing note if calendar mode has >= 15F swing
                    if state.get("event_weather"):
                        temps = [x["weather"]["temp_f"] for x in state["event_weather"]]
                        if max(temps) - min(temps) >= 15:
                            req.notes.append(
                                f"Day temperature swing of {round(max(temps) - min(temps))}°F: layering recommended."
                            )
                    state["requirements"] = req.model_dump()
                    state["warnings"] = list(req.notes)
                    result_obs = state["requirements"]

                elif tool_name == "get_dress_guidance":
                    guidance = get_dress_guidance(args.get("activity") or state["activity"])
                    state["dress_guidance"] = guidance
                    result_obs = guidance

                elif tool_name == "parse_outfit_text":
                    parsed = parse_outfit_text(state["_outfit_text"])
                    state["outfit_items"] = parsed
                    result_obs = parsed

                elif tool_name == "select_pieces":
                    if state["requirements"] is None:
                        raise ToolExecutionError("Apply weather rules before selecting pieces.")
                    act = args.get("activity") or state["activity"]
                    sl, notes = select_pieces(state["requirements"], profile, activity=act)
                    state["shortlisted_pieces"] = sl
                    state["requirements"]["notes"] = notes
                    state["warnings"] = list(notes)
                    result_obs = {"shortlisted_pieces": sl, "notes": notes}

                elif tool_name == "ask_clarification":
                    question = str(args.get("question", "Could you describe the items you are wearing in more detail?"))
                    probs = validate_review_output(question)
                    if probs:
                        raise ToolExecutionError("; ".join(probs))
                    res.update(
                        ok=True,
                        needs_clarification=True,
                        text=question,
                        notes=state.get("warnings", []),
                    )
                    entry["observation"] = "clarification requested"
                    return res

                elif tool_name in ("submit_outfit", "submit_calendar_plan"):
                    piece_ids = list(args.get("piece_ids") or [])
                    desc = str(args.get("description", ""))[:1500]
                    probs = validate_recommendation(
                        OutfitRecommendation(piece_ids=piece_ids, description=desc),
                        state.get("requirements") or {},
                        profile,
                        shortlist=state.get("shortlisted_pieces"),
                        wardrobe_by_id=wardrobe_by_id,
                    )
                    if probs:
                        msg = "; ".join(probs)
                        res["safeguards"].append(f"Constraint/output check rejected draft: {msg}")
                        entry["observation"] = {"rejected": probs}
                        if retried:
                            res["message"] = f"Can't produce a safe recommendation: {msg}"
                            res["partial_text"] = _best_partial_result(state)
                            return res
                        retried = True
                        step_observations.append({"rejected": probs, "action_required": "Fix violations and resubmit."})
                        break
                    res.update(
                        ok=True,
                        text=desc,
                        pieces=[wardrobe_by_id[pid] for pid in piece_ids if pid in wardrobe_by_id],
                        notes=state.get("warnings", []),
                    )
                    entry["observation"] = "accepted"
                    return res

                elif tool_name == "submit_review":
                    desc = str(args.get("description", ""))[:1500]
                    probs = validate_review_output(desc)
                    if probs:
                        msg = "; ".join(probs)
                        res["safeguards"].append(f"Tone/output check rejected draft: {msg}")
                        entry["observation"] = {"rejected": probs}
                        if retried:
                            res["message"] = f"Can't produce a safe recommendation: {msg}"
                            res["partial_text"] = _best_partial_result(state)
                            return res
                        retried = True
                        step_observations.append({"rejected": probs, "action_required": "Remove body/unsafe terms and resubmit."})
                        break
                    res.update(
                        ok=True,
                        text=desc,
                        pieces=[
                            items[0]
                            for items in (state.get("shortlisted_pieces") or {}).values()
                            if items
                        ],
                        notes=state.get("warnings", []),
                    )
                    entry["observation"] = "accepted"
                    return res

                else:
                    raise ToolExecutionError(f"Unknown tool '{tool_name}'.")

                entry["observation"] = result_obs
                step_observations.append(result_obs)

            except ToolExecutionError as exc:
                res["message"] = f"Stopped: loop iteration limit ({MAX_ITERS}) reached. Returning best partial result."
                entry["observation"] = f"error: {exc}"
                return res

        obs = step_observations[0] if len(step_observations) == 1 else step_observations

    res["safeguards"].append(f"Loop cap: reached max {MAX_ITERS} iterations.")
    res["partial_text"] = _best_partial_result(state)
    res["message"] = "Stopped: loop iteration limit (6) reached. Returning best partial result."
    return res
