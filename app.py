"""User-friendly, colorful Streamlit UI for the Weather- and Occasion-Aware Outfit Agent."""
from __future__ import annotations

import html

import datetime as dt
import os
from pathlib import Path

from dotenv import load_dotenv
import streamlit as st

from agent.loop import run_agent
from agent.profile import (
    build_profile_from_survey,
    load_profile_json,
    load_sample_profiles,
    save_profile_json,
)
from agent.router import route_request
from agent.validators import (
    ACTIVITIES,
    BRANDS,
    COLORS,
    FITS,
    STYLE_PRESENTATIONS,
    SWATCH,
    VIBES,
    ValidationError,
    validate_ics_upload,
)

load_dotenv()

st.set_page_config(
    page_title="Outfit Agent | Weather & Occasion Stylist",
    page_icon="🧥",
    layout="wide",
)

# ---------- Custom Colorful CSS ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    h1, h2, h3 { font-family: 'Poppins', sans-serif !important; }

    .block-container { padding-top: 2rem; max-width: 1200px; }

    .hero-banner {
        background: linear-gradient(120deg, #D95D39 0%, #F0A202 52%, #2B7A78 100%);
        padding: 1.8rem 2.2rem; border-radius: 22px; color: #fff;
        margin-bottom: 1.5rem; box-shadow: 0 10px 30px rgba(217, 93, 57, 0.25);
    }
    .hero-banner h1 { margin: 0; font-size: 2.1rem; font-weight: 700; color: #fff; }
    .hero-banner p { margin: 0.4rem 0 0 0; font-size: 1rem; color: rgba(255,255,255,0.95); }
    .status-pill {
        display: inline-block; padding: 5px 13px; border-radius: 999px;
        font-size: 0.78rem; font-weight: 600; margin: 10px 6px 0 0;
        background: rgba(255,255,255,0.2); color: #fff;
        border: 1px solid rgba(255,255,255,0.4); backdrop-filter: blur(4px);
    }

    .profile-card {
        background: #fff; border: 1px solid #EFE7DF; border-left: 6px solid #2B7A78;
        padding: 1rem 1.3rem; border-radius: 16px; margin-bottom: 1rem;
        box-shadow: 0 4px 14px rgba(0,0,0,0.04);
    }
    .vibe-tag {
        display: inline-block; background: linear-gradient(135deg, #2B7A78, #3AAFA9);
        color: #fff; padding: 3px 12px; border-radius: 999px;
        font-size: 0.78rem; font-weight: 600; margin-right: 5px;
    }
    .avoid-tag {
        display: inline-block; background: #FFE4E1; color: #9B2226;
        border: 1px solid #F5B7B1; padding: 3px 11px; border-radius: 999px;
        font-size: 0.78rem; font-weight: 600; margin-right: 5px;
    }

    .piece-card {
        background: #fff; border: 1px solid #EFE7DF; border-top: 5px solid #D95D39;
        border-radius: 16px; padding: 1rem; margin-bottom: 0.7rem; min-height: 130px;
        box-shadow: 0 4px 14px rgba(0,0,0,0.05); transition: transform .15s, box-shadow .15s;
    }
    .piece-card:hover { transform: translateY(-4px); box-shadow: 0 10px 22px rgba(0,0,0,0.10); }
    .piece-emoji { font-size: 1.6rem; }
    .piece-cat {
        font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.08em;
        color: #2B7A78; font-weight: 700; margin-top: 4px;
    }
    .piece-name {
        font-size: 1rem; font-weight: 600; color: #1F2421;
        margin: 0.2rem 0 0.45rem 0; text-transform: capitalize;
    }
    .swatch-chip {
        display: inline-flex; align-items: center; gap: 6px; background: #fff;
        border: 1px solid #E6DDD3; border-radius: 999px; padding: 5px 12px 5px 7px;
        margin: 3px 6px 3px 0; font-size: 0.82rem; color: #1F2421;
    }
    .swatch-dot {
        display: inline-block; width: 16px; height: 16px; border-radius: 50%;
        border: 1px solid rgba(0,0,0,0.25);
    }

    .router-badge {
        background: #EAF4F4; border: 1px solid #B7D9D7; border-left: 6px solid #2B7A78;
        padding: 0.75rem 1.1rem; border-radius: 14px; margin-bottom: 0.9rem; font-size: 0.9rem;
    }
    .safeguard-badge {
        background: #FFF0EE; border: 1px solid #F5C2BC; border-left: 6px solid #C1121F;
        color: #780000; padding: 0.75rem 1.1rem; border-radius: 14px;
        margin-bottom: 0.7rem; font-size: 0.9rem; font-weight: 500;
    }
    .result-box {
        background: linear-gradient(180deg, #FFFFFF 0%, #FFF8EC 100%);
        border: 1px solid #F3E3C3; border-left: 6px solid #F0A202; border-radius: 18px;
        padding: 1.3rem 1.5rem; margin: 0.5rem 0 1.2rem 0; line-height: 1.7;
        box-shadow: 0 6px 20px rgba(240,162,2,0.10);
    }
    .result-title { font-family: 'Poppins', sans-serif; font-weight: 600; font-size: 1.1rem; margin-bottom: 0.6rem; }
    .field-pill {
        display: inline-block; background: #EDE7E0; color: #3D405B; padding: 2px 8px;
        border-radius: 6px; font-size: 0.74rem; font-family: monospace; margin: 2px 4px 2px 0;
    }

    div.stButton > button[kind="primary"] {
        border-radius: 14px; font-weight: 600; padding: 0.65rem 1rem;
        box-shadow: 0 6px 16px rgba(217,93,57,0.30);
    }
    div[data-testid="stMetric"] {
        background: #fff; border: 1px solid #EFE7DF; border-radius: 16px;
        padding: 0.8rem 1rem; box-shadow: 0 3px 10px rgba(0,0,0,0.04);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Session State ----------
if "profile" not in st.session_state:
    st.session_state.profile = None
if "page" not in st.session_state:
    st.session_state.page = "survey"
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_routing" not in st.session_state:
    st.session_state.last_routing = None
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

SAMPLE_ICS_PATH = Path(__file__).resolve().parent / "tests" / "fixtures" / "sample_day.ics"

# ---------- Sidebar: Settings & Quick Presets ----------
with st.sidebar:
    st.header("Settings & Demo Controls")
    weather_mode = st.radio(
        "Weather Data Source",
        ["live", "mock"],
        index=1 if os.getenv("OUTFIT_WEATHER_MODE", "live") == "mock" else 0,
        format_func=lambda x: "Live Open-Meteo API" if x == "live" else "Mock Weather Fixtures",
    )
    os.environ["OUTFIT_WEATHER_MODE"] = weather_mode
    if weather_mode == "mock":
        mock_scene = st.selectbox(
            "Mock Scenario",
            ["cold_windy", "rainy", "mild_clear", "large_swing", "stale", "api_error"],
            format_func=lambda s: {
                "cold_windy": "Cold & Windy (34°F, 16 mph)",
                "rainy": "Rainy Day (52°F, 80% rain)",
                "mild_clear": "Mild & Clear (68°F, 5% rain)",
                "large_swing": "Large Temp Swing (36°F -> 62°F)",
                "stale": "Stale Forecast (>3h old - Safeguard)",
                "api_error": "API Failure (Safeguard)",
            }[s],
        )
        os.environ["OUTFIT_MOCK_SCENARIO"] = mock_scene

    st.divider()
    st.subheader("Quick Sample Profiles")
    sample_profiles = load_sample_profiles()
    sample_labels = {
        "polished_job_seeker": "Polished Job Seeker",
        "streetwear_cropped": "Streetwear (Cropped Fit)",
        "cozy_preppy": "Cozy & Preppy",
    }
    sample_choice = st.selectbox(
        "Pick a preset",
        ["(select)"] + list(sample_profiles.keys()),
        format_func=lambda k: sample_labels.get(k, k),
    )
    if sample_choice != "(select)" and st.button("Load Preset Profile", use_container_width=True):
        st.session_state.profile = sample_profiles[sample_choice]
        st.session_state.page = "main"
        st.rerun()

    if st.session_state.profile is not None:
        if st.button("Go to Style Survey", use_container_width=True):
            st.session_state.page = "survey"
            st.rerun()
        if st.button("Reset / Clear Profile", use_container_width=True):
            st.session_state.profile = None
            st.session_state.page = "survey"
            st.session_state.last_result = None
            st.session_state.last_routing = None
            st.rerun()

# ---------- Hero Banner ----------
llm_ready = bool(os.getenv("OPENROUTER_API_KEY") or os.getenv("ANTHROPIC_API_KEY")) and os.getenv("OUTFIT_OFFLINE") != "1"
if llm_ready:
    provider = "OpenRouter" if os.getenv("OPENROUTER_API_KEY") else "Anthropic"
    engine_label = f"LLM ReAct + Router ({provider}: {os.getenv('OUTFIT_MODEL') or 'default model'})"
else:
    engine_label = "Deterministic Offline Policy"

weather_badge = (
    f"Mock: {os.getenv('OUTFIT_MOCK_SCENARIO', 'cold_windy')}"
    if os.getenv("OUTFIT_WEATHER_MODE", "live") == "mock"
    else "Live Open-Meteo Weather"
)

st.markdown(
    f"""
    <div class="hero-banner">
        <h1>Outfit Designer Agent</h1>
        <p>Text-based outfit styling and reviews tailored to your personal survey, activity, and hourly forecast.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Page Routing: Step 0 (Survey) vs Page 1 (Main Stylist) ----------
current = st.session_state.profile

if st.session_state.page == "survey" or current is None:
    st.subheader("Step 0: Tell Me Your Style")

    with st.form("style_survey"):
        pres_labels = {"female": "Female", "male": "Male", "gender neutral": "Gender neutral"}
        style_presentation = st.radio(
            "Wardrobe section / style presentation",
            STYLE_PRESENTATIONS,
            index=STYLE_PRESENTATIONS.index(current.style_presentation) if current else STYLE_PRESENTATIONS.index("gender neutral"),
            horizontal=True,
            format_func=lambda x: pres_labels[x],
        )
        c_left, c_right = st.columns(2)
        with c_left:
            default_brands = [b for b in (current.brands if current else []) if b in BRANDS]
            other_default = ", ".join(b for b in (current.brands if current else []) if b not in BRANDS)
            brands = st.multiselect("Brands you wear", BRANDS, default=default_brands)
            other_brand = st.text_input("Other brand (optional, max 40 chars)", value=other_default, max_chars=40)
            vibes = st.multiselect(
                "Style vibes (pick up to 3)",
                VIBES,
                default=current.vibes if current else ["clean/minimal"],
                max_selections=3,
            )
            wont_wear_text = st.text_input(
                "Things you won't wear (comma separated, max 5)",
                value=", ".join(current.wont_wear) if current else "",
                placeholder="e.g. loafers, shorts, hoodie",
            )
        with c_right:
            fit_tops = st.selectbox(
                "Preferred fit for tops",
                FITS,
                index=FITS.index(current.fit_tops) if current else FITS.index("mix"),
            )
            fit_bottoms = st.selectbox(
                "Preferred fit for bottoms",
                FITS,
                index=FITS.index(current.fit_bottoms) if current else FITS.index("mix"),
            )
            colors_like = st.multiselect(
                "Colors you wear most",
                COLORS,
                default=current.colors_like if current else ["black", "navy"],
            )
            colors_avoid = st.multiselect(
                "Colors to avoid",
                COLORS,
                default=current.colors_avoid if current else [],
            )

        btn_col1, btn_col2 = st.columns([2, 1])
        submitted = btn_col1.form_submit_button(
            "Save Style Profile & Continue ->", type="primary", use_container_width=True
        )
        cancel = btn_col2.form_submit_button("Back to Stylist", use_container_width=True) if current is not None else False

        if cancel:
            st.session_state.page = "main"
            st.rerun()
        if submitted:
            try:
                prof = build_profile_from_survey(
                    style_presentation=style_presentation,
                    brands=brands,
                    other_brand=other_brand,
                    vibes=vibes,
                    fit_tops=fit_tops,
                    fit_bottoms=fit_bottoms,
                    colors_like=colors_like,
                    colors_avoid=colors_avoid,
                    wont_wear_text=wont_wear_text,
                )
                st.session_state.profile = prof
                st.session_state.page = "main"
                st.rerun()
            except Exception as exc:
                st.error(f"Please fix survey input: {exc}")
    st.stop()

# ---------- Page 1: Profile Summary + Mode Selector + Results ----------
vibe_html = "".join(f"<span class='vibe-tag'>{v}</span>" for v in current.vibes) or "<span class='vibe-tag'>any vibe</span>"
avoid_html = "".join(f"<span class='avoid-tag'>no {c}</span>" for c in current.colors_avoid) or "<span style='color:#666;font-size:0.82rem;'>none</span>"
col_info, col_btn = st.columns([4, 1])
with col_info:
    st.markdown(
        f"""
        <div class="profile-card">
            <strong>Your Style Profile</strong> &nbsp;|&nbsp;
            Section: <b>{current.style_presentation.title()}</b> &nbsp;|&nbsp;
            Fits: <b>{current.fit_tops}</b> tops / <b>{current.fit_bottoms}</b> bottoms<br/>
            <div style="margin-top:6px;">Vibes: {vibe_html} &nbsp; Avoid colors: {avoid_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_btn:
    if st.button("Edit Style Survey", use_container_width=True):
        st.session_state.page = "survey"
        st.rerun()

# ---------- Request Inputs (single Smart Auto-Route form) ----------
st.subheader("What would you like help with?")


AUTO_ACTIVITY = "Auto-detect from my request"


def _reset_recommendation() -> None:
    st.session_state.last_result = None
    st.session_state.last_routing = None
    st.session_state.free_request_text = ""
    st.session_state.uploader_key += 1
    st.session_state.activity_choice = AUTO_ACTIVITY
    st.session_state.time_mode = "Now"

ics_bytes: bytes | None = None
ics_filename = "schedule.ics"

with st.container(border=True):
    free_request = st.text_area(
        "Ask in plain English: I'll figure out whether you want an outfit, a day plan, or a review",
        placeholder="Examples: 'What should I wear to a job fair?' or 'I am wearing a gray hoodie, jeans, and sneakers'",
        max_chars=300,
        key="free_request_text",
    )

    c1, c2, c3 = st.columns([1.3, 1.2, 1.5])
    with c1:
        location = st.text_input("City / Location", "Villanova, PA", max_chars=80)
    with c2:
        activity_choice = st.selectbox(
            "Activity / Occasion",
            [AUTO_ACTIVITY] + list(ACTIVITIES),
            key="activity_choice",
        )
    with c3:
        time_mode = st.radio("When?", ["Now", "Pick date & hour"], horizontal=True, key="time_mode")
        if time_mode == "Now":
            when_dt = dt.datetime.now().replace(minute=0, second=0, microsecond=0)
        else:
            today = dt.date.today()
            dc, hc = st.columns(2)
            d = dc.date_input(
                "Date", today, min_value=today, max_value=today + dt.timedelta(days=6)
            )
            h = hc.slider("Hour", 0, 23, 9)
            when_dt = dt.datetime.combine(d, dt.time(h))

    ics_bytes = None
    ics_filename = "schedule.ics"

    outfit_text = free_request

    b1, b2 = st.columns([3, 1])
    run_clicked = b1.button("Get Outfit Advice", type="primary", use_container_width=True)
    b2.button("Clear / Reset", use_container_width=True, on_click=_reset_recommendation)

if run_clicked:
    routing = route_request(
        st.session_state.profile,
        selected_mode=None,
        free_text=free_request,
        has_ics=False,
    )
    st.session_state.last_routing = routing

    if routing["route"] == "survey":
        st.session_state.last_result = None
        st.warning("Please save your Style Survey above before requesting an outfit.")
    else:

        run_activity = routing.get("activity", "other")
        if activity_choice != AUTO_ACTIVITY:
            run_activity = activity_choice
        
        with st.spinner("Running ReAct outfit agent..."):
            st.session_state.last_result = run_agent(
                mode=routing["route"],
                activity=run_activity,
                location=location,
                when=when_dt,
                profile=st.session_state.profile,
                outfit_text=outfit_text,
                ics_bytes=ics_bytes,
                ics_filename=ics_filename,
            )

# ---------- Results Panel ----------
if st.session_state.last_routing and st.session_state.last_result:
    routing = st.session_state.last_routing
    result = st.session_state.last_result

    st.markdown(
        f"<div class='router-badge'><b>Adaptive Router:</b> routed to <code>{html.escape(routing['route'])}</code> "
        f"(<i>{html.escape(routing['method'])}</i>) &mdash; {html.escape(routing['reason'])}</div>",
        unsafe_allow_html=True,
    )

    for sg in result.get("safeguards", []):
        st.markdown(
            f"<div class='safeguard-badge'><b>Safeguard Fired:</b> {html.escape(sg)}</div>",
        )

    if result.get("ok"):
        if result.get("needs_clarification"):
            st.info(result["text"])
        else:
            weather_obs = next(
                (e["observation"] for e in result.get("trace", [])
                 if e.get("action") == "get_weather" and isinstance(e.get("observation"), dict)),
                None,
            )
            if weather_obs and result.get("mode") != "calendar":
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("🌡️ Temp", f"{weather_obs['temp_f']}°F")
                m2.metric("🥶 Feels like", f"{weather_obs['feels_like_f']}°F")
                m3.metric("🌧️ Rain chance", f"{weather_obs['precip_probability']}%")
                m4.metric("💨 Wind", f"{weather_obs['wind_mph']} mph")
            formatted_text = html.escape(result["text"]).replace("\n", "<br/>")
            st.markdown(
                f"<div class='result-box'><b>Stylist Recommendation</b><br/><br/>{formatted_text}</div>",
                unsafe_allow_html=True,
            )

            pieces = result.get("pieces", [])
            if pieces:
                st.markdown("**Color Palette**")
                chips_html = "".join(
                    f"<span class='swatch-chip'>"
                    f"<span class='swatch-dot' style='background:{SWATCH.get(c, '#ccc')};'></span>"
                    f"<b>{html.escape(c)}</b> &middot; {html.escape(p['name'])}</span>"
                    for p in pieces
                    for c in p["colors"]
                )
                st.markdown(chips_html, unsafe_allow_html=True)

                CAT_EMOJI = {"top": "👕", "bottom": "👖", "outerwear": "🧥", "shoes": "👟", "accessory": "🕶️"}

                st.markdown("**Recommended Pieces**")
                cols = st.columns(min(len(pieces), 5))
                for idx, piece in enumerate(pieces):
                    with cols[idx % len(cols)]:
                        color_dots = " ".join(
                            f"<span class='swatch-dot' style='background:{SWATCH.get(c, '#ccc')};vertical-align:middle;'></span>"
                            for c in piece["colors"]
                        )
                        st.markdown(
                            f"""
                            <div class="piece-card">
                                <div class="piece-emoji">{CAT_EMOJI.get(piece['category'], '👗')}</div>
                                <div class="piece-cat">{html.escape(piece['category'])}</div>
                                <div class="piece-cat">{html.escape(piece['category'])}</div>
                                <div class="piece-name">{html.escape(piece['name'])}</div>
                                <div>{color_dots} <span style="font-size:0.8rem;color:#555;">fit: {piece.get('fit', 'mix')}</span></div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
    else:
        st.warning(result.get("message", "Could not produce a recommendation."))
        if result.get("partial_text"):
            st.code(result["partial_text"], language="text")

    with st.expander("Agent Trace & Context Management Audit", expanded=False):
        st.markdown("**1. Top-Level Router Decision**")
        st.json(routing)
        st.markdown("**2. ReAct Loop Steps (Thought -> Action -> Observation)**")
        for entry in result.get("trace", []):
            fields_html = "".join(f"<span class='field-pill'>{f}</span>" for f in entry["fields_sent_to_model"])
            st.markdown(
                f"**Step {entry['step']}** &mdash; Action: `{entry['action']}`<br/>"
                f"Thought: _{html.escape(entry['thought'])}_<br/>"
                f"Fields passed to model: {fields_html}",
                unsafe_allow_html=True,
            )
            with st.container():
                c_arg, c_obs = st.columns(2)
                c_arg.caption("Arguments")
                c_arg.json(entry["args"])
                c_obs.caption("Observation")
                c_obs.write(entry["observation"])
            st.divider()
