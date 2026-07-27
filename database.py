# database.py
"""
JSON-safe Supabase database layer for Singing Analytics Coach.

Fixes:
- TypeError during save_analysis()
- NumPy/Pandas values not JSON serializable
- NaN / inf values being rejected by Supabase
- temporary Supabase httpx connection failures

Supports:
- Local .env
- Streamlit Cloud secrets
- songs, takes, note_stats, pitch_events
"""

import os
import time
import math
from datetime import date, datetime

import streamlit as st
from dotenv import load_dotenv
from supabase import create_client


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


@st.cache_resource
def get_client():
    if not SUPABASE_URL or not SUPABASE_KEY:
        raise RuntimeError(
            "Supabase is not configured. Add SUPABASE_URL and SUPABASE_KEY to Streamlit secrets or local .env."
        )

    return create_client(SUPABASE_URL, SUPABASE_KEY)


# ---------------------------------------------------------
# Safe conversion helpers
# ---------------------------------------------------------

def to_native(value):
    """
    Convert NumPy/Pandas/Python values into JSON-safe native values.
    Supabase/PostgREST can reject np.float64, np.int64, NaN, inf, etc.
    """

    if value is None:
        return None

    # Pandas NA / NaN
    try:
        if hasattr(value, "isna"):
            pass
    except Exception:
        pass

    try:
        import pandas as pd
        if pd.isna(value):
            return None
    except Exception:
        pass

    # NumPy scalar conversion
    try:
        import numpy as np

        if isinstance(value, np.integer):
            return int(value)

        if isinstance(value, np.floating):
            value = float(value)

        if isinstance(value, np.bool_):
            return bool(value)

        if isinstance(value, np.ndarray):
            return [to_native(v) for v in value.tolist()]
    except Exception:
        pass

    # Python floats: remove NaN / inf
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return float(value)

    if isinstance(value, int):
        return int(value)

    if isinstance(value, bool):
        return bool(value)

    if isinstance(value, (date, datetime)):
        return str(value)

    if isinstance(value, dict):
        return {str(k): to_native(v) for k, v in value.items()}

    if isinstance(value, (list, tuple, set)):
        return [to_native(v) for v in value]

    return value


def clean_payload(payload):
    """
    Converts all values in a dict to JSON-safe values.
    """

    return {key: to_native(value) for key, value in payload.items()}


def clean_payload_list(payload_list):
    """
    Converts a list of dicts to JSON-safe values.
    """

    return [clean_payload(item) for item in payload_list if isinstance(item, dict)]


# ---------------------------------------------------------
# Supabase execution helpers
# ---------------------------------------------------------

def safe_execute(query_builder, fallback=None, retries=3, delay_seconds=1, operation_name="Supabase operation"):
    last_error = None

    for attempt in range(retries + 1):
        try:
            return query_builder.execute()
        except Exception as exc:
            last_error = exc

            if attempt < retries:
                time.sleep(delay_seconds)

    if fallback is not None:
        print(f"{operation_name} failed after retries: {last_error}")
        return fallback

    raise RuntimeError(
        f"{operation_name} failed after multiple retries. "
        "Please try again in a few seconds."
    ) from last_error


def safe_data(query_builder, fallback=None, retries=3, delay_seconds=1, operation_name="Supabase read"):
    if fallback is None:
        fallback = []

    result = safe_execute(
        query_builder=query_builder,
        fallback=fallback,
        retries=retries,
        delay_seconds=delay_seconds,
        operation_name=operation_name,
    )

    if isinstance(result, list):
        return result

    return result.data or fallback


def _clean_text(value):
    if value is None:
        return None

    value = str(value).strip()

    if not value:
        return None

    return value


def _normalize_artist(artist_name=None, artist=None):
    if artist_name is None and artist is not None:
        artist_name = artist

    return _clean_text(artist_name)


# ---------------------------------------------------------
# Core functions used by app.py
# ---------------------------------------------------------

def get_or_create_song(song_name, artist_name=None, artist=None):
    client = get_client()

    song_name = _clean_text(song_name) or "Untitled Song"
    artist_name = _normalize_artist(
        artist_name=artist_name,
        artist=artist
    )

    # Find all records with the same song name first.
    existing_songs = safe_data(
        client
        .table("songs")
        .select("*")
        .eq("song_name", song_name),
        fallback=[],
        retries=3,
        delay_seconds=1,
        operation_name="Find existing song",
    )

    # Match artist safely, treating NULL and empty text as the same.
    for existing_song in existing_songs:
        existing_artist = _clean_text(
            existing_song.get("artist_name")
        )

        if existing_artist == artist_name:
            return existing_song

    payload = clean_payload({
        "song_name": song_name,
        "artist_name": artist_name,
    })

    try:
        created = safe_execute(
            client.table("songs").insert(payload),
            retries=3,
            delay_seconds=1,
            operation_name="Create song",
        ).data

        if created:
            return created[0]

    except Exception:
        # A duplicate could have been created between lookup and insert.
        retry_songs = safe_data(
            client
            .table("songs")
            .select("*")
            .eq("song_name", song_name),
            fallback=[],
            retries=3,
            delay_seconds=1,
            operation_name="Recheck existing song",
        )

        for existing_song in retry_songs:
            existing_artist = _clean_text(
                existing_song.get("artist_name")
            )

            if existing_artist == artist_name:
                return existing_song

        raise

    raise RuntimeError("Song could not be created in Supabase.")


def save_analysis(song_name=None, artist_name=None, take_number=None, practice_date=None, report=None, artist=None, **kwargs):
    """
    Save analysis safely.

    The **kwargs makes this function tolerant if app.py passes extra fields.
    """

    client = get_client()

    if report is None:
        report = {}

    # Tolerate alternate names from app.py
    if song_name is None:
        song_name = kwargs.get("song")

    artist_name = _normalize_artist(artist_name=artist_name, artist=artist)

    song = get_or_create_song(song_name=song_name, artist_name=artist_name)

    summary = report.get("summary", {}) or {}

    take_payload = clean_payload({
        "song_id": song.get("id"),
        "take_number": take_number,
        "practice_date": str(practice_date) if practice_date else str(date.today()),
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
        "coach_tips": to_native(report.get("coach_tips", [])),
    })

    created_take = safe_execute(
        client.table("takes").insert(take_payload),
        retries=3,
        delay_seconds=1,
        operation_name="Save take",
    ).data

    if not created_take:
        raise RuntimeError("Take could not be saved in Supabase.")

    saved_take = created_take[0]
    take_id = saved_take.get("id")

    # Optional: note stats
    note_stats = report.get("note_stats", []) or []

    if note_stats and take_id:
        note_payload = []

        for item in note_stats:
            note_payload.append(clean_payload({
                "take_id": take_id,
                "note": item.get("note"),
                "count": item.get("count"),
                "avg_error_cents": item.get("avg_error_cents"),
                "median_error_cents": item.get("median_error_cents"),
                "sharp_percent": item.get("sharp_percent"),
                "flat_percent": item.get("flat_percent"),
                "within_20_percent": item.get("within_20_percent"),
                "within_30_percent": item.get("within_30_percent"),
            }))

        note_payload = clean_payload_list(note_payload)

        try:
            safe_execute(
                client.table("note_stats").insert(note_payload),
                retries=2,
                delay_seconds=1,
                operation_name="Save note stats",
            )
        except Exception as exc:
            print(f"Skipping note_stats save due to error: {exc}")

    # Optional: pitch events
    pitch_events = report.get("pitch_events", []) or []

    if pitch_events and take_id:
        event_payload = []

        for item in pitch_events:
            event_payload.append(clean_payload({
                "take_id": take_id,
                "time": item.get("time"),
                "note": item.get("note"),
                "frequency": item.get("frequency"),
                "target_frequency": item.get("target_frequency"),
                "cents_error": item.get("cents_error"),
                "abs_error_cents": item.get("abs_error_cents"),
                "event_type": item.get("event_type"),
                "severity": item.get("severity"),
            }))

        event_payload = clean_payload_list(event_payload)

        try:
            safe_execute(
                client.table("pitch_events").insert(event_payload),
                retries=2,
                delay_seconds=1,
                operation_name="Save pitch events",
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

    return safe_data(
        query,
        fallback=[],
        retries=3,
        delay_seconds=1,
        operation_name="Fetch takes",
    )


def get_all_note_stats():
    client = get_client()

    query = (
        client
        .table("note_stats")
        .select("*, takes(*, songs(*))")
    )

    return safe_data(
        query,
        fallback=[],
        retries=3,
        delay_seconds=1,
        operation_name="Fetch note stats",
    )


def get_all_songs():
    client = get_client()

    query = (
        client
        .table("songs")
        .select("*")
        .order("created_at", desc=False)
    )

    return safe_data(
        query,
        fallback=[],
        retries=3,
        delay_seconds=1,
        operation_name="Fetch songs",
    )


def compare_latest_to_previous(song_name, artist_name=None, artist=None):
    client = get_client()

    song_name = _clean_text(song_name)
    artist_name = _normalize_artist(artist_name=artist_name, artist=artist)

    if not song_name:
        return None

    query = client.table("songs").select("*").eq("song_name", song_name)

    if artist_name:
        query = query.eq("artist_name", artist_name)
    else:
        query = query.is_("artist_name", "null")

    songs = safe_data(
        query.limit(1),
        fallback=[],
        retries=3,
        delay_seconds=1,
        operation_name="Find song for comparison",
    )

    if not songs:
        return None

    song_id = songs[0]["id"]

    takes = safe_data(
        client
        .table("takes")
        .select("*")
        .eq("song_id", song_id)
        .order("practice_date", desc=True)
        .order("take_number", desc=True)
        .limit(2),
        fallback=[],
        retries=3,
        delay_seconds=1,
        operation_name="Fetch comparison takes",
    )

    if len(takes) < 2:
        return None

    latest = takes[0]
    previous = takes[1]

    def diff(metric):
        latest_value = latest.get(metric)
        previous_value = previous.get(metric)

        if latest_value is None or previous_value is None:
            return None

        try:
            return round(float(latest_value) - float(previous_value), 2)
        except Exception:
            return None

    return {
        "latest": latest,
        "previous": previous,
        "score_change": diff("score"),
        "avg_error_change": diff("avg_error"),
        "within_30_change": diff("within_30"),
        "wobble_score_change": diff("wobble_score"),
        "stable_percent_change": diff("stable_percent"),
        "sharp_percent_change": diff("sharp_percent"),
        "flat_percent_change": diff("flat_percent"),
    }


def delete_song(song_id):
    client = get_client()

    if not song_id:
        return False

    safe_execute(
        client.table("songs").delete().eq("id", song_id),
        retries=3,
        delay_seconds=1,
        operation_name="Delete song",
    )

    return True
