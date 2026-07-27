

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

# Add this near the top of database.py, after imports and get_client()

import time


def safe_execute_query(query_builder, fallback=None, retries=2, delay_seconds=1):
    """
    Executes a Supabase query safely.

    On Streamlit Cloud refresh, Supabase/httpx can sometimes throw temporary
    connection errors. Without this wrapper, the whole app crashes.
    """

    if fallback is None:
        fallback = []

    last_error = None

    for attempt in range(retries + 1):
        try:
            response = query_builder.execute()
            return response.data or fallback
        except Exception as exc:
            last_error = exc

            if attempt < retries:
                time.sleep(delay_seconds)

    print(f"Supabase read failed after retries: {last_error}")
    return fallback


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


def get_or_create_song(song_name, artist=None):
    client = get_client()

    song_name = (song_name or "").strip()
    artist = _normalize_artist(artist)

    if not song_name:
        raise ValueError("Song name is required.")

    query = client.table("songs").select("*").eq("song_name", song_name)

    if artist:
        query = query.eq("artist", artist)
    else:
        query = query.is_("artist", "null")

    existing = query.limit(1).execute().data

    if existing:
        return existing[0]

    payload = {
        "song_name": song_name,
        "artist": artist,
    }

    response = client.table("songs").insert(payload).execute()
    return response.data[0]


def save_analysis(song_name, artist, practice_date, take_number, file_name, report):
    client = get_client()

    song = get_or_create_song(song_name, artist)

    summary = report.get("summary", {}) or {}
    note_stats = report.get("note_stats", []) or []
    pitch_events = report.get("pitch_events", []) or []
    coach_tips = report.get("coach_tips", []) or []

    payload = {
        "song_id": song["id"],
        "practice_date": str(practice_date),
        "take_number": int(take_number),
        "file_name": file_name,

        "pitch_accuracy_score": summary.get("pitch_accuracy_score"),
        "avg_error_cents": summary.get("avg_error_cents"),
        "median_error_cents": summary.get("median_error_cents"),
        "percent_within_20_cents": summary.get("percent_within_20_cents"),
        "percent_within_30_cents": summary.get("percent_within_30_cents"),

        "wobble_score": summary.get("wobble_score"),
        "stable_percent": summary.get("stable_percent"),
        "moderate_wobble_percent": summary.get("moderate_wobble_percent"),
        "heavy_wobble_percent": summary.get("heavy_wobble_percent"),

        "sharp_percent": summary.get("sharp_percent"),
        "flat_percent": summary.get("flat_percent"),
        "vocal_range_low": summary.get("vocal_range_low"),
        "vocal_range_high": summary.get("vocal_range_high"),

        "coach_tips": coach_tips,
    }

    take_response = client.table("takes").insert(payload).execute()
    saved_take = take_response.data[0]
    take_id = saved_take["id"]

    # Save note-level stats if the table schema supports it.
    # If Supabase rejects these rows, keep the main take saved and continue.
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
            client.table("note_stats").insert(note_payload).execute()
        except Exception as exc:
            # Do not crash the app if old Supabase schema is missing a column.
            print(f"WARNING: note_stats insert skipped: {exc}")

    # Save pitch events if the table schema supports it.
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
            client.table("pitch_events").insert(event_payload).execute()
        except Exception as exc:
            print(f"WARNING: pitch_events insert skipped: {exc}")

    return saved_take


# Replace these read functions in database.py with the versions below.


def get_all_takes():
    """
    Safely fetch all takes with related song details.
    If Supabase temporarily fails during refresh, return [] instead of crashing.
    """

    client = get_client()

    query = (
        client
        .table("takes")
        .select("*, songs(*)")
        .order("practice_date", desc=False)
        .order("take_number", desc=False)
    )

    return safe_execute_query(query, fallback=[])


def get_all_note_stats():
    """
    Safely fetch note-level stats with take and song context.
    If Supabase temporarily fails during refresh, return [] instead of crashing.
    """

    client = get_client()

    query = (
        client
        .table("note_stats")
        .select("*, takes(*, songs(*))")
    )

    return safe_execute_query(query, fallback=[])


def get_all_songs():
    """
    Safely fetch songs.
    If Supabase temporarily fails during refresh, return [] instead of crashing.
    """

    client = get_client()

    query = (
        client
        .table("songs")
        .select("*")
        .order("created_at", desc=False)
    )

    return safe_execute_query(query, fallback=[])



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
