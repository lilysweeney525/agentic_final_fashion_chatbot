"""Top-level adaptive router (UI selection first, LLM fallback for free-text requests)."""
from __future__ import annotations
import re

import json
import os
from typing import Any
from agent.rules import ACTIVITY_FORMALITY

from agent.prompts import ROUTER_SYSTEM_PROMPT
from agent.validators import UserProfile, sanitize_text


FASHION_PATTERN = re.compile(
    r"\b(wear\w*|outfit\w*|dress\w*|cloth\w*|jacket|coat|shoes?|boots?|sneakers?|shirt|pants|jeans|"
    r"sweater|hoodie|style|styling|fashion|layer\w*|swap|look|attire|weather|rain|cold|warm|"
    r"interview|party|dinner|date|class|gym)\b"
)


def _heuristic_classify(text: str, has_ics: bool = False) -> tuple[str, str]:
    t = text.lower()
    if t and not FASHION_PATTERN.search(t):
        return "off_topic", "Request doesn't appear to be about clothing or outfits."
    if any(
        k in t
        for k in ("i'm wearing", "im wearing", "am wearing", "wearing a", "review my", "rate my", "swap", "outfit check")
    ):
        return "review", "Free-text describes a current outfit; routing to Mode C (review)."
    return "outfit", "Free-text requests an outfit recommendation; routing to Mode A (outfit)."


def route_request(
    profile: UserProfile | None,
    selected_mode: str | None = None,
    free_text: str = "",
    has_ics: bool = False,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Route request to survey, outfit (Mode A), calendar (Mode B), or review (Mode C)."""
    if profile is None:
        return {
            "route": "survey",
            "mode": "survey",
            "method": "rule",
            "reason": "No user profile exists yet; routing to Step 0 style survey first.",
        }

    if selected_mode in ("outfit", "calendar", "review"):
        return {
            "route": selected_mode,
            "mode": selected_mode,
            "method": "ui_selection",
            "reason": f"User selected '{selected_mode}' mode in the UI.",
        }

    cleaned = sanitize_text(free_text, 300)
    if has_ics:
        return {
            "route": "calendar",
            "mode": "calendar",
            "method": "rule",
            "reason": "An .ics calendar file was supplied; routing to Mode B (calendar).",
        }

    if use_llm and cleaned and os.getenv("OUTFIT_OFFLINE") != "1":
        try:
            raw_txt = ""
            if os.getenv("OPENROUTER_API_KEY"):
                from openai import OpenAI

                client = OpenAI(
                    base_url="https://openrouter.ai/api/v1",
                    api_key=os.environ["OPENROUTER_API_KEY"],
                )
                resp = client.chat.completions.create(
                    model=os.getenv("OUTFIT_MODEL") or "anthropic/claude-sonnet-5.5",
                    max_tokens=1000,
                    messages=[
                        {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                        {"role": "user", "content": cleaned},
                    ],
                )
                raw_txt = (resp.choices[0].message.content or "").strip()
            elif os.getenv("ANTHROPIC_API_KEY"):
                import anthropic

                client = anthropic.Anthropic()
                resp = client.messages.create(
                    model=os.getenv("OUTFIT_MODEL", "claude-sonnet-4-5"),
                    max_tokens=1000,
                    system=ROUTER_SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": cleaned}],
                )
                raw_txt = " ".join(b.text for b in resp.content if b.type == "text").strip()

            print("ROUTER raw_txt:", repr(raw_txt))
            if raw_txt:
                raw_txt = raw_txt.removeprefix("```json").removesuffix("```").strip()
                parsed = json.loads(raw_txt)
                mode = parsed.get("mode")
                activity = str(parsed.get("activity", "other")).lower().strip()
                if activity not in ACTIVITY_FORMALITY:
                    activity = "other"
                if mode in ("outfit", "review"):
                    return {
                        "route": mode,
                        "mode": mode,
                        "activity": activity,
                        "method": "llm_classification",
                        "reason": sanitize_text(parsed.get("reason", "Classified free-text request."), 160),
                    }
        except Exception as exc:
            print("ROUTER ERROR:", type(exc).__name__, exc)

    mode, reason = _heuristic_classify(cleaned, has_ics)
    return {
        "route": mode,
        "mode": mode,
        "activity": "other",
        "method": "heuristic_fallback",
        "reason": reason,
    }
