

# database.py
"""
Database layer for Singing Analytics Coach.

Cloud-safe fixes included:
- Reads Supabase credentials from Streamlit secrets first, then .env locally.
- Saves the main take even if note_stats or pitch_events insert fails.
- get_all_note_stats() does not order by note_stats.created_at.

Why this matters:
If Supabase note_stats schema does not exactly match database.py, the app should not crash.
The main song/take analysis will still save.
"""

import os

import streamlit as st
from dotenv import load_dotenv
from supabase import create_client

# Add this near the top of database.py, after imports

import time


def safe_execute(query_builder, fallback=None, retries=3, delay_seconds=1, operation_name="Supabase operation"):
    """
    Safely executes a Supabase query/mutation with retries.

    Why:
    Streamlit Cloud can occasionally hit httpx.ConnectError while talking to Supabase.
    This prevents one temporary network hiccup from crashing the app immediately.

    For read operations:
    - pass fallback=[]

    For write operations:
    - keep fallback=None so we can show a proper error if saving truly fails
    """

    last_error = None

    for attempt in range(retries + 1):
        try:
            response = query_builder.execute()
            return response
        except Exception as exc:
            last_error = exc

            if attempt < retries:
                time.sleep(delay_seconds)

    if fallback is not None:
        print(f"{operation_name} failed after retries: {last_error}")
        return fallback

    raise RuntimeError(
        f"{operation_name} failed after multiple retries. "
        "This is usually a temporary Supabase connection issue. "
        "Please click Analyze Performance again in a few seconds."
    ) from last_error


def safe_data(query_builder, fallback=None, retries=3, delay_seconds=1, operation_name="Supabase read"):
    """
    Returns response.data safely.
    """

    if fallback is None:
        fallback = []

    result = safe_execute(
        query_builder,
        fallback=fallback,
        retries=retries,
        delay_seconds=delay_seconds,
        operation_name=operation_name
    )

    if isinstance(result, list):
        return result

    return result.data or fallback



load_dotenv()


def get_secret_value(key):
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass

    return os.getenv(key)


SUPABASE_URL = get_secret_value("SUPABASE_URL")
SUPABASE_KEY = get_secret_value("SUPABASE_KEY")


def get_client():
    if not SUPABASE_URL or not SUPABASE_KEY:
        raise RuntimeError(
            "Supabase is not configured. Add SUPABASE_URL and SUPABASE_KEY to Streamlit secrets."
        )
    return create_client(SUPABASE_URL, SUPABASE_KEY)


def _normalize_artist(artist):
    artist = (artist or "").strip()
    return artist if artist else None


def _safe_number(value):
    try:
        if value is None:
            return None
        return float(value)
    except Exception:
        return None


# Replace these functions in database.py with the versions below.
# Keep your other functions as they are unless they also call .execute() directly.


def get_or_create_song(song_name, artist_name=None):
    """
    Find existing song or create it.
    Uses retry-safe Supabase calls to avoid httpx.ConnectError crashes.
    """

    client = get_client()

    song_name = (song_name or "").strip()
    artist_name = (artist_name or "").strip() or None

    if not song_name:
        song_name = "Untitled Song"

    query = client.table("songs").select("*").eq("song_name", song_name)

    if artist_name:
        query = query.eq("artist_name", artist_name)
    else:
        query = query.is_("artist_name", "null")

    existing = safe_data(
        query.limit(1),
        fallback=[],
        retries=3,
        delay_seconds=1,
        operation_name="Find existing song"
    )

    if existing:
        return existing[0]

    payload = {
        "song_name": song_name,
        "artist_name": artist_name,
    }

    created = safe_execute(
        client.table("songs").insert(payload),
        retries=3,
        delay_seconds=1,
        operation_name="Create song"
    ).data

    if not created:
        raise RuntimeError("Song could not be created in Supabase.")

    return created[0]


def save_analysis(song_name, artist_name=None, take_number=None, practice_date=None, report=None, artist=None):
    """
    Save analysis safely.

    Compatible with app.py calls that pass either:
    - artist_name
    - artist
    """

    client = get_client()

    if report is None:
        report = {}

    if artist_name is None and artist is not None:
        artist_name = artist

    song = get_or_create_song(song_name, artist_name)
    summary = report.get("summary", {})

    take_payload = {
        "song_id": song["id"],
        "take_number": take_number,
        "practice_date": str(practice_date) if practice_date else None,
        "score": summary.get("pitch_accuracy_score"),
        "avg_error": summary.get("avg_error_cents"),
        "median_error": summary.get("median_error_cents"),
        "within_20": summary.get("percent_within_20_cents"),
        "within_30": summary.get("percent_within_30_cents"),
        "wobble_score": summary.get("wobble_score"),
        "stable_percent": summary.get("stable_percent"),
        "moderate_wobble_percent": summary.get("moderate_wobble_percent"),
        "heavy_wobble_percent": summary.get("heavy_wobble_percent"),
        "sharp_percent": summary.get("sharp_percent"),
        "flat_percent": summary.get("flat_percent"),
        "vocal_range_low": summary.get("vocal_range_low"),
        "vocal_range_high": summary.get("vocal_range_high"),
        "coach_tips": report.get("coach_tips", []),
    }

    created_take = safe_execute(
        client.table("takes").insert(take_payload),
        retries=3,
        delay_seconds=1,
        operation_name="Save take"
    ).data

    if not created_take:
        raise RuntimeError("Take could not be saved in Supabase.")

    saved_take = created_take[0]
    take_id = saved_take["id"]

    # Save note stats. If this optional layer fails, don't crash the whole upload.
    note_stats = report.get("note_stats", []) or []

    if note_stats:
        note_payload = []

        for item in note_stats:
            note_payload.append({
                "take_id": take_id,
                "note": item.get("note"),
                "count": item.get("count"),
                "avg_error_cents": item.get("avg_error_cents"),
                "median_error_cents": item.get("median_error_cents"),
                "sharp_percent": item.get("sharp_percent"),
                "flat_percent": item.get("flat_percent"),
                "within_20_percent": item.get("within_20_percent"),
                "within_30_percent": item.get("within_30_percent"),
            })

        try:
            safe_execute(
                client.table("note_stats").insert(note_payload),
                retries=2,
                delay_seconds=1,
                operation_name="Save note stats"
            )
        except Exception as exc:
            print(f"Skipping note_stats save due to error: {exc}")

    # Save pitch events. If this optional layer fails, don't crash the whole upload.
    pitch_events = report.get("pitch_events", []) or []

    if pitch_events:
        event_payload = []

        for item in pitch_events:
            event_payload.append({
                "take_id": take_id,
                "time": item.get("time"),
                "note": item.get("note"),
                "frequency": item.get("frequency"),
                "target_frequency": item.get("target_frequency"),
                "cents_error": item.get("cents_error"),
                "abs_error_cents": item.get("abs_error_cents"),
                "event_type": item.get("event_type"),
                "severity": item.get("severity"),
            })

        try:
            safe_execute(
                client.table("pitch_events").insert(event_payload),
                retries=2,
                delay_seconds=1,
                operation_name="Save pitch events"
            )
        except Exception as exc:
            print(f"Skipping pitch_events save due to error: {exc}")

    return saved_take


def get_all_takes():
    client = get_client()

    query = (
        client
        .table("takes")
        .select("*, songs(*)")
        .order("practice_date", desc=False)
        .order("take_number", desc=False)
    )

    return safe_data(query, fallback=[], operation_name="Fetch takes")


def get_all_note_stats():
    client = get_client()

    query = (
        client
        .table("note_stats")
        .select("*, takes(*, songs(*))")
    )

    return safe_data(query, fallback=[], operation_name="Fetch note stats")


def get_all_songs():
    client = get_client()

    query = (
        client
        .table("songs")
        .select("*")
        .order("created_at", desc=False)
    )

    return safe_data(query, fallback=[], operation_name="Fetch songs")




def compare_latest_to_previous(song_name, artist=None):
    client = get_client()

    song_name = (song_name or "").strip()
    artist = _normalize_artist(artist)

    query = client.table("songs").select("*").eq("song_name", song_name)

    if artist:
        query = query.eq("artist", artist)
    else:
        query = query.is_("artist", "null")

    songs = query.limit(1).execute().data

    if not songs:
        return None

    song = songs[0]

    takes = (
        client
        .table("takes")
        .select("*")
        .eq("song_id", song["id"])
        .order("practice_date", desc=False)
        .order("take_number", desc=False)
        .execute()
        .data
        or []
    )

    if len(takes) < 2:
        return None

    previous = takes[-2]
    latest = takes[-1]

    def diff(field):
        try:
            return round(float(latest.get(field) or 0) - float(previous.get(field) or 0), 1)
        except Exception:
            return 0

    return {
        "pitch_accuracy_change": diff("pitch_accuracy_score"),
        "avg_error_change": diff("avg_error_cents"),
        "wobble_score_change": diff("wobble_score"),
        "stable_percent_change": diff("stable_percent"),
    }


def delete_song(song_id):
    client = get_client()

    takes = client.table("takes").select("id").eq("song_id", song_id).execute().data or []
    take_ids = [take["id"] for take in takes]

    for take_id in take_ids:
        try:
            client.table("note_stats").delete().eq("take_id", take_id).execute()
        except Exception as exc:
            print(f"WARNING: note_stats delete skipped: {exc}")

        try:
            client.table("pitch_events").delete().eq("take_id", take_id).execute()
        except Exception as exc:
            print(f"WARNING: pitch_events delete skipped: {exc}")

    client.table("takes").delete().eq("song_id", song_id).execute()
    client.table("songs").delete().eq("id", song_id).execute()

    return True
