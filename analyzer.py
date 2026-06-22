# analyzer.py
"""
Robust pitch analyzer for Singing Analytics Coach.

This version fixes:
ValueError: Could not find a frequency/pitch column in the uploaded file.

It accepts:
- CSV
- TXT
- comma, tab, semicolon, or space separated files
- one pitch value per line
- two columns such as time + frequency
- columns named frequency, freq, pitch, pitch_hz, Pitch (Hz), f0, hz, etc.
"""

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd


NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

PITCH_COLUMN_CANDIDATES = [
    "frequency",
    "freq",
    "pitch",
    "pitch_hz",
    "pitchhz",
    "pitch hz",
    "pitch (hz)",
    "f0",
    "f0_hz",
    "f0 hz",
    "hz",
    "detected_frequency",
    "detected frequency",
    "mean_frequency",
    "mean frequency",
    "fundamental_frequency",
    "fundamental frequency",
    "voice_frequency",
    "voice frequency",
]

TIME_COLUMN_CANDIDATES = [
    "time",
    "timestamp",
    "seconds",
    "second",
    "sec",
    "time_s",
    "time s",
    "time (s)",
    "t",
]


def clean_column_name(name):
    name = str(name).strip().lower()
    name = name.replace("\ufeff", "")
    name = re.sub(r"\s+", " ", name)
    return name


def frequency_to_midi(freq):
    if freq is None or pd.isna(freq) or float(freq) <= 0:
        return None
    return 69 + 12 * math.log2(float(freq) / 440.0)


def midi_to_frequency(midi_note):
    return 440.0 * (2 ** ((midi_note - 69) / 12))


def midi_to_note_name(midi_note):
    if midi_note is None:
        return "-"
    rounded = int(round(midi_note))
    note_name = NOTE_NAMES[rounded % 12]
    octave = (rounded // 12) - 1
    return f"{note_name}{octave}"


def frequency_to_note_and_error(freq):
    midi = frequency_to_midi(freq)
    if midi is None:
        return "-", None, None

    nearest_midi = int(round(midi))
    target_freq = midi_to_frequency(nearest_midi)
    note_name = midi_to_note_name(nearest_midi)
    cents_error = 1200 * math.log2(float(freq) / target_freq)

    return note_name, target_freq, cents_error


def read_file_flexibly(file_path):
    path = Path(file_path)

    attempts = [
        {"sep": None, "engine": "python"},
        {"sep": ",", "engine": "python"},
        {"sep": "\t", "engine": "python"},
        {"sep": ";", "engine": "python"},
        {"sep": r"\s+", "engine": "python"},
        {"sep": None, "engine": "python", "header": None},
        {"sep": ",", "engine": "python", "header": None},
        {"sep": "\t", "engine": "python", "header": None},
        {"sep": ";", "engine": "python", "header": None},
        {"sep": r"\s+", "engine": "python", "header": None},
    ]

    best_df = None
    best_score = -1

    for kwargs in attempts:
        try:
            df = pd.read_csv(path, **kwargs)

            if df is None or df.empty:
                continue

            numeric_score = 0

            for col in df.columns:
                numeric_score += pd.to_numeric(df[col], errors="coerce").notna().sum()

            if numeric_score > best_score:
                best_score = numeric_score
                best_df = df
        except Exception:
            continue

    if best_df is None or best_df.empty:
        raise ValueError("Could not read this file. Please upload a CSV or TXT file with pitch frequency values.")

    return best_df


def choose_pitch_column(df):
    original_columns = list(df.columns)
    cleaned_columns = {col: clean_column_name(col) for col in original_columns}

    for original, cleaned in cleaned_columns.items():
        if cleaned in PITCH_COLUMN_CANDIDATES:
            return original

    for original, cleaned in cleaned_columns.items():
        if any(word in cleaned for word in ["frequency", "pitch", "f0", "hz"]):
            return original

    numeric_candidates = []

    for col in original_columns:
        values = pd.to_numeric(df[col], errors="coerce").dropna()

        if values.empty:
            continue

        in_pitch_range = values[(values >= 50) & (values <= 2000)]

        numeric_candidates.append({
            "column": col,
            "total_numeric": len(values),
            "pitch_like_count": len(in_pitch_range),
            "pitch_like_ratio": len(in_pitch_range) / len(values) if len(values) else 0,
        })

    if not numeric_candidates:
        return None

    numeric_candidates = sorted(
        numeric_candidates,
        key=lambda item: (
            item["pitch_like_count"],
            item["pitch_like_ratio"],
            item["total_numeric"],
        ),
        reverse=True,
    )

    best = numeric_candidates[0]

    if best["pitch_like_count"] > 0:
        return best["column"]

    return None


def choose_time_column(df, pitch_col):
    original_columns = list(df.columns)
    cleaned_columns = {col: clean_column_name(col) for col in original_columns}

    for original, cleaned in cleaned_columns.items():
        if original == pitch_col:
            continue
        if cleaned in TIME_COLUMN_CANDIDATES:
            return original

    for original, cleaned in cleaned_columns.items():
        if original == pitch_col:
            continue
        if "time" in cleaned or "sec" in cleaned:
            return original

    if len(original_columns) >= 2:
        possible_time_col = original_columns[0]
        if possible_time_col != pitch_col:
            values = pd.to_numeric(df[possible_time_col], errors="coerce").dropna()
            if not values.empty:
                return possible_time_col

    return None


def load_pitch_file(file_path):
    df = read_file_flexibly(file_path)

    df = df.dropna(how="all")
    df = df.dropna(axis=1, how="all")

    if df.empty:
        raise ValueError("The uploaded file is empty.")

    pitch_col = choose_pitch_column(df)

    if pitch_col is None:
        available_columns = ", ".join([str(c) for c in df.columns])
        raise ValueError(
            "Could not find a frequency/pitch column. "
            "Use a column named frequency, pitch, pitch_hz, f0, or hz. "
            f"Detected columns: {available_columns}"
        )

    time_col = choose_time_column(df, pitch_col)

    result = pd.DataFrame()
    result["frequency"] = pd.to_numeric(df[pitch_col], errors="coerce")

    if time_col is not None:
        result["time"] = pd.to_numeric(df[time_col], errors="coerce")
    else:
        result["time"] = np.arange(len(result)) * 0.05

    result = result.dropna(subset=["frequency"])
    result = result[result["frequency"] > 0].copy()
    result = result[(result["frequency"] >= 50) & (result["frequency"] <= 2000)].copy()

    if result.empty:
        raise ValueError(
            "The file was readable, but no usable pitch values were found. "
            "Pitch/frequency values should usually be between 50 and 2000 Hz."
        )

    result["time"] = result["time"].ffill().fillna(0)

    return result.reset_index(drop=True)


def calculate_wobble_metrics(df):
    if df.empty or len(df) < 3:
        return {
            "wobble_score": 100.0,
            "stable_percent": 100.0,
            "moderate_wobble_percent": 0.0,
            "heavy_wobble_percent": 0.0,
        }

    error_series = pd.to_numeric(df["abs_error_cents"], errors="coerce").dropna()

    if error_series.empty:
        return {
            "wobble_score": 0.0,
            "stable_percent": 0.0,
            "moderate_wobble_percent": 0.0,
            "heavy_wobble_percent": 0.0,
        }

    rolling_change = error_series.diff().abs().fillna(0)

    stable_percent = round((rolling_change <= 10).mean() * 100, 1)
    moderate_wobble_percent = round(((rolling_change > 10) & (rolling_change <= 30)).mean() * 100, 1)
    heavy_wobble_percent = round((rolling_change > 30).mean() * 100, 1)

    wobble_score = max(0, 100 - (moderate_wobble_percent * 0.6 + heavy_wobble_percent * 1.4))
    wobble_score = round(wobble_score, 1)

    return {
        "wobble_score": wobble_score,
        "stable_percent": stable_percent,
        "moderate_wobble_percent": moderate_wobble_percent,
        "heavy_wobble_percent": heavy_wobble_percent,
    }


def build_note_stats(df):
    if df.empty:
        return []

    grouped = (
        df.groupby("note")
        .agg(
            count=("note", "count"),
            avg_error_cents=("abs_error_cents", "mean"),
            median_error_cents=("abs_error_cents", "median"),
            sharp_percent=("is_sharp", "mean"),
            flat_percent=("is_flat", "mean"),
            within_20_percent=("within_20", "mean"),
            within_30_percent=("within_30", "mean"),
        )
        .reset_index()
    )

    grouped["sharp_percent"] = grouped["sharp_percent"] * 100
    grouped["flat_percent"] = grouped["flat_percent"] * 100
    grouped["within_20_percent"] = grouped["within_20_percent"] * 100
    grouped["within_30_percent"] = grouped["within_30_percent"] * 100

    for col in grouped.columns:
        if col != "note":
            grouped[col] = grouped[col].round(1)

    grouped = grouped.sort_values("avg_error_cents", ascending=False)

    return grouped.to_dict(orient="records")


def build_pitch_events(df):
    if df.empty:
        return []

    events = df[df["abs_error_cents"] >= 30].copy()

    if events.empty:
        return []

    events["event_type"] = np.where(events["cents_error"] > 0, "Sharp", "Flat")
    events["severity"] = np.where(
        events["abs_error_cents"] >= 60,
        "High",
        np.where(events["abs_error_cents"] >= 40, "Medium", "Low"),
    )

    events = events[
        [
            "time",
            "note",
            "frequency",
            "target_frequency",
            "cents_error",
            "abs_error_cents",
            "event_type",
            "severity",
        ]
    ].copy()

    events = events.sort_values("abs_error_cents", ascending=False).head(100)

    for col in ["time", "frequency", "target_frequency", "cents_error", "abs_error_cents"]:
        events[col] = events[col].round(2)

    return events.to_dict(orient="records")


def build_coach_tips(summary, note_stats):
    tips = []

    score = summary.get("pitch_accuracy_score", 0)
    avg_error = summary.get("avg_error_cents", 0)
    sharp_percent = summary.get("sharp_percent", 0)
    flat_percent = summary.get("flat_percent", 0)
    stable_percent = summary.get("stable_percent", 0)
    heavy_wobble_percent = summary.get("heavy_wobble_percent", 0)

    if score >= 85:
        tips.append("Strong pitch session. Keep practicing at this pace and focus on consistency.")
    elif score >= 70:
        tips.append("Good base. Slow the song down and clean up the notes that drift more than 30 cents.")
    else:
        tips.append("Focus on accuracy first. Practice short sections slowly before singing the full song.")

    if avg_error > 35:
        tips.append("Your average pitch error is high. Use a tuner and hold each note until it feels centered.")
    elif avg_error > 20:
        tips.append("Your pitch is close, but some notes need cleaner landings.")

    if sharp_percent > flat_percent + 10:
        tips.append("You tend to sing sharp. Relax your jaw and reduce vocal pressure on higher notes.")
    elif flat_percent > sharp_percent + 10:
        tips.append("You tend to sing flat. Add more breath support and aim slightly higher before settling into the note.")
    else:
        tips.append("Your sharp and flat tendencies are fairly balanced. Work on centered note starts.")

    if stable_percent < 60 or heavy_wobble_percent > 20:
        tips.append("Pitch stability needs work. Practice holding comfortable notes for 4 seconds without drifting.")

    if note_stats:
        weakest = note_stats[0]
        tips.append(f"Your weakest note area appears to be {weakest.get('note')}. Practice this note slowly 5 times.")

    return tips[:6]


def analyze_pitch_file(file_path):
    df = load_pitch_file(file_path)

    rows = []

    for _, row in df.iterrows():
        freq = float(row["frequency"])
        note, target_freq, cents_error = frequency_to_note_and_error(freq)

        if cents_error is None:
            continue

        rows.append({
            "time": float(row["time"]),
            "frequency": freq,
            "note": note,
            "target_frequency": target_freq,
            "cents_error": cents_error,
            "abs_error_cents": abs(cents_error),
        })

    analysis_df = pd.DataFrame(rows)

    if analysis_df.empty:
        summary = {
            "pitch_accuracy_score": 0.0,
            "avg_error_cents": 0.0,
            "median_error_cents": 0.0,
            "percent_within_20_cents": 0.0,
            "percent_within_30_cents": 0.0,
            "sharp_percent": 0.0,
            "flat_percent": 0.0,
            "vocal_range_low": "-",
            "vocal_range_high": "-",
            "wobble_score": 0.0,
            "stable_percent": 0.0,
            "moderate_wobble_percent": 0.0,
            "heavy_wobble_percent": 0.0,
        }

        return {
            "summary": summary,
            "note_stats": [],
            "pitch_events": [],
            "coach_tips": ["No usable pitch values were found in the uploaded file."],
        }

    analysis_df["within_20"] = analysis_df["abs_error_cents"] <= 20
    analysis_df["within_30"] = analysis_df["abs_error_cents"] <= 30
    analysis_df["is_sharp"] = analysis_df["cents_error"] > 20
    analysis_df["is_flat"] = analysis_df["cents_error"] < -20

    avg_error = round(float(analysis_df["abs_error_cents"].mean()), 1)
    median_error = round(float(analysis_df["abs_error_cents"].median()), 1)
    within_20 = round(float(analysis_df["within_20"].mean() * 100), 1)
    within_30 = round(float(analysis_df["within_30"].mean() * 100), 1)

    pitch_accuracy_score = round(
        max(0, min(100, (within_30 * 0.65) + (within_20 * 0.25) + max(0, 100 - avg_error) * 0.10)),
        1,
    )

    sharp_percent = round(float(analysis_df["is_sharp"].mean() * 100), 1)
    flat_percent = round(float(analysis_df["is_flat"].mean() * 100), 1)

    midi_values = analysis_df["frequency"].apply(frequency_to_midi).dropna()

    if not midi_values.empty:
        low_note = midi_to_note_name(midi_values.min())
        high_note = midi_to_note_name(midi_values.max())
    else:
        low_note = "-"
        high_note = "-"

    wobble = calculate_wobble_metrics(analysis_df)

    summary = {
        "pitch_accuracy_score": pitch_accuracy_score,
        "avg_error_cents": avg_error,
        "median_error_cents": median_error,
        "percent_within_20_cents": within_20,
        "percent_within_30_cents": within_30,
        "sharp_percent": sharp_percent,
        "flat_percent": flat_percent,
        "vocal_range_low": low_note,
        "vocal_range_high": high_note,
        **wobble,
    }

    note_stats = build_note_stats(analysis_df)
    pitch_events = build_pitch_events(analysis_df)
    coach_tips = build_coach_tips(summary, note_stats)

    return {
        "summary": summary,
        "note_stats": note_stats,
        "pitch_events": pitch_events,
        "coach_tips": coach_tips,
    }
