"""
MoodFit Backend API
===================
FastAPI-powered backend that generates AI-driven wellness activity
recommendations using Google Gemini. The response schema mirrors the
ActivitySuggestion data model used in the Android client.
"""

import json
import os
import re
import time

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Environment & Gemini client setup
# ---------------------------------------------------------------------------
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY is not set. "
        "Create a .env file and add GEMINI_API_KEY=<your_key>."
    )

client = genai.Client(api_key=GEMINI_API_KEY)
MODEL = "gemini-2.5-flash"

# ---------------------------------------------------------------------------
# Valid mood values (must match MoodFitViewModel moods)
# ---------------------------------------------------------------------------
VALID_MOODS = {"Happy", "Stressed", "Tired", "Productive", "Bored"}

# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class RecommendationRequest(BaseModel):
    mood: str = Field(
        ...,
        description="User's current mood. One of: Happy, Stressed, Tired, Productive, Bored.",
        examples=["Stressed"],
    )
    user_context: str | None = Field(
        default=None,
        description="Optional free-text context that personalises the response.",
        examples=["Sedang hujan di luar dan saya memiliki waktu luang 30 menit"],
    )
    language: str = Field(
        default="English",
        description="Language for title and description fields. E.g. English, Indonesian, Spanish.",
    )
    health_data: str | None = Field(
        default=None,
        description="Optional wearable telemetry string, e.g. 'Heart Rate: 85 BPM, Stress Index: 64/100'.",
    )


class ActivitySuggestion(BaseModel):
    """Mirrors com.example.model.ActivitySuggestion in the Android app."""
    title: str
    description: str
    duration: str
    type: str        # Mental | Physical | Social | Creative
    category: str    # Mindfulness | Fitness | Recreation | Productivity


class RecommendationResponse(BaseModel):
    status: str
    mood: str
    language: str
    recommendations: list[ActivitySuggestion]


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="MoodFit API",
    description="AI-powered wellness activity recommendations for the MoodFit Android app.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten this in production
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Helper: build Gemini prompt (mirrors MoodFitRepository.kt logic)
# ---------------------------------------------------------------------------
def build_prompt(mood: str, user_context: str | None, language: str, health_data: str | None) -> str:
    hw_context = (
        f"The user's health tracker indicates: {health_data}. "
        "Tailor the activities to this physical state."
        if health_data
        else ""
    )
    custom_context = (
        f'The user specifically describes their current state/mood as: "{user_context}". '
        "Prioritise this description when tailoring the activities."
        if user_context
        else ""
    )
    seed = int(time.time())

    return f"""
Generate exactly 3 personalised activities for someone who is feeling '{mood}'. {custom_context} {hw_context}
Each activity must be highly relevant, practical, and well-being-focused.

The output fields "title" and "description" MUST be generated in the {language} language.

Return the output as a raw JSON array of objects with NO other text.
Each object MUST have these exact properties:
- "title": a short, encouraging activity name
- "description": a highly actionable and exciting description of what to do
- "duration": a realistic duration (e.g., "10 mins", "30 mins")
- "type": select exactly one of: "Mental", "Physical", "Social", "Creative"
- "category": select exactly one of: "Mindfulness", "Fitness", "Recreation", "Productivity"

Do NOT wrap in markdown ```json blocks. Return ONLY the raw JSON array string.
Make it uplifting and specific to the mood '{mood}'.
Randomness seed: {seed}. Generate unique and creative ideas that feel fresh.
""".strip()


def clean_json(raw: str) -> str:
    """Strip markdown fences that Gemini sometimes adds."""
    clean = raw.strip()
    clean = re.sub(r"^```json\s*", "", clean)
    clean = re.sub(r"^```\s*", "", clean)
    clean = re.sub(r"\s*```$", "", clean)
    return clean.strip()


# ---------------------------------------------------------------------------
# Offline fallback (mirrors OfflineRecommendations.kt)
# ---------------------------------------------------------------------------
OFFLINE_FALLBACK: dict[str, list[dict]] = {
    "Stressed": [
        {"title": "Box Breathing", "description": "Inhale 4s, hold 4s, exhale 4s, hold 4s. Repeat 5 times to calm your nervous system.", "duration": "5 mins", "type": "Mental", "category": "Mindfulness"},
        {"title": "Quick Walk Outside", "description": "Step outside for a brisk 10-minute walk. Fresh air and movement reset your stress hormones.", "duration": "10 mins", "type": "Physical", "category": "Fitness"},
        {"title": "Gratitude Journal", "description": "Write 3 things you are grateful for right now. Shifts focus from stressors to positives.", "duration": "5 mins", "type": "Mental", "category": "Mindfulness"},
    ],
    "Happy": [
        {"title": "Share Your Joy", "description": "Text or call someone you care about and share your good mood – positivity is contagious!", "duration": "10 mins", "type": "Social", "category": "Recreation"},
        {"title": "Creative Doodling", "description": "Grab a pen and let your happy energy flow into spontaneous drawings or patterns.", "duration": "15 mins", "type": "Creative", "category": "Recreation"},
        {"title": "Dance Break", "description": "Put on your favourite upbeat song and dance freely for the full duration. Enjoy it!", "duration": "5 mins", "type": "Physical", "category": "Fitness"},
    ],
    "Tired": [
        {"title": "Power Nap", "description": "Set a 20-minute timer and lie down. A short nap restores alertness without grogginess.", "duration": "20 mins", "type": "Mental", "category": "Mindfulness"},
        {"title": "Stretch & Breathe", "description": "Do gentle neck rolls, shoulder shrugs, and spinal twists to release physical tension.", "duration": "10 mins", "type": "Physical", "category": "Fitness"},
        {"title": "Hydrate & Snack", "description": "Drink a full glass of water and eat a light, nutritious snack to re-energise your body.", "duration": "5 mins", "type": "Physical", "category": "Fitness"},
    ],
    "Productive": [
        {"title": "Deep Work Sprint", "description": "Use the Pomodoro technique: 25 minutes of focused work on your top priority task.", "duration": "25 mins", "type": "Mental", "category": "Productivity"},
        {"title": "Inbox Zero Blitz", "description": "Clear your email or task backlog aggressively. Capture the productive momentum!", "duration": "20 mins", "type": "Mental", "category": "Productivity"},
        {"title": "Learn Something New", "description": "Spend 15 minutes on a tutorial, article, or course chapter in a skill you want to develop.", "duration": "15 mins", "type": "Mental", "category": "Productivity"},
    ],
    "Bored": [
        {"title": "Mini Creative Project", "description": "Sketch a character, write a poem, or compose a short melody. Let creativity spark excitement.", "duration": "20 mins", "type": "Creative", "category": "Recreation"},
        {"title": "Explore Outdoors", "description": "Take a walk in a different direction than usual. Notice 5 new things in your environment.", "duration": "15 mins", "type": "Physical", "category": "Recreation"},
        {"title": "Call a Friend", "description": "Reach out to a friend you haven't spoken to in a while. Reconnect and see what they've been up to.", "duration": "15 mins", "type": "Social", "category": "Recreation"},
    ],
}


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "service": "MoodFit API", "version": "1.0.0"}


@app.get("/health", tags=["Health"])
def health_check():
    return {"status": "ok"}


@app.post(
    "/api/recommendations",
    response_model=RecommendationResponse,
    summary="Get AI-powered activity recommendations based on mood",
    tags=["Recommendations"],
)
def get_recommendations(body: RecommendationRequest):
    # ── Validate mood ──────────────────────────────────────────────────────
    if body.mood not in VALID_MOODS:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid mood '{body.mood}'. Must be one of: {sorted(VALID_MOODS)}.",
        )

    prompt = build_prompt(body.mood, body.user_context, body.language, body.health_data)

    # ── Call Gemini ────────────────────────────────────────────────────────
    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.7,
                max_output_tokens=1024,
            ),
        )
        raw_text = response.text or ""
        cleaned = clean_json(raw_text)
        data = json.loads(cleaned)

        recommendations = [ActivitySuggestion(**item) for item in data]

        return RecommendationResponse(
            status="success",
            mood=body.mood,
            language=body.language,
            recommendations=recommendations,
        )

    except (json.JSONDecodeError, KeyError, TypeError):
        # Gemini responded but JSON could not be parsed → use offline fallback
        fallback = OFFLINE_FALLBACK.get(body.mood, OFFLINE_FALLBACK["Stressed"])
        return RecommendationResponse(
            status="fallback",
            mood=body.mood,
            language=body.language,
            recommendations=[ActivitySuggestion(**a) for a in fallback],
        )

    except Exception as exc:
        err_str = str(exc)
        # 429 quota exhausted or any other transient Gemini error
        # → return offline fallback instead of crashing with 503
        if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "quota" in err_str.lower():
            fallback = OFFLINE_FALLBACK.get(body.mood, OFFLINE_FALLBACK["Stressed"])
            return RecommendationResponse(
                status="fallback",
                mood=body.mood,
                language=body.language,
                recommendations=[ActivitySuggestion(**a) for a in fallback],
            )
        # Unexpected error → still raise 503
        raise HTTPException(
            status_code=503,
            detail=f"Gemini API error: {err_str}",
        )
