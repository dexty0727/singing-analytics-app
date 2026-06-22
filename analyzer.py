# analyzer.py
"""
Cloud-safe pitch analyzer for Singing Analytics Coach.

The app calls:
    analyze_pitch_file(file_path)

Works with:
- CSV with headers: time,frequency
- CSV without headers
- TXT with one frequency per line
- comma, tab, semicolon, or whitespace separated files
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd


NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def frequency_to_midi(freq):
    try:
        freq = float(freq)
    except Exception:
        return None

    if freq <= 0 or pd.isna(freq):
        return None

    return 69 + 12 * math.log2(freq / 440.0)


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

    try:
        cents_error = 1200 * math.log2(float(freq) / target_freq)
    except Exception:
        return "-", None, None

    return note_name, target_freq, cents_error


def _read_pitch_file_raw(file_path):
    """
    Robust parser for cloud uploads.
    """

    attempts = [
        {"sep": ",", "engine": "python", "header": 0},
        {"sep": ",", "engine": "python", "header": None},
        {"sep": "\t", "engine": "python", "header": 0},
        {"sep": "\t", "engine": "python", "header": None},
        {"sep": ";", "engine": "python", "header": 0},
        {"sep": ";", "engine": "python", "header": None},
        {"sep": r"\s+", "engine": "python", "header": None},
    ]

    for kwargs in attempts:
        try:
            df = pd.read_csv(file_path, **kwargs)

            if df is not None and not df.empty:
                return df
        except Exception:
            pass

    # Fallback: manually extract all numbers from file.
    values = []

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = (
                line.strip()
                .replace(",", " ")
                .replace(";", " ")
                .replace("\t", " ")
            )

            for token in line.split():
                try:
                    values.append(float(token))
                except Exception:
                    pass

    if values:
        return pd.DataFrame({"frequency": values})

    raise ValueError(
        "Could not read pitch file. Upload CSV/TXT with a frequency column or one frequency value per line."
    )


def load_pitch_file(file_path):
    df = _read_pitch_file_raw(file_path)

    if df is None or df.empty:
        raise ValueError("Uploaded pitch file is empty.")

    df.columns = [str(c).strip().lower() for c in df.columns]

    time_col = None
    freq_col = None

    time_candidates = [
        "time",
        "timestamp",
        "seconds",
        "second",
        "sec",
        "t",
        "time_seconds",
        "start_time",
    ]

    freq_candidates = [
        "frequency",
        "freq",
        "pitch",
        "hz",
        "f0",
        "detected_freq",
        "detected_frequency",
    ]

    for col in time_candidates:
        if col in df.columns:
            time_col = col
            break

    for col in freq_candidates:
        if col in df.columns:
            freq_col = col
            break

    if freq_col is None:
        numeric_candidates = []

        for col in df.columns:
            numeric = pd.to_numeric(df[col], errors="coerce")
            valid_count = numeric.notna().sum()

            if valid_count == 0:
                continue

            median_value = numeric.dropna().median()

            numeric_candidates.append({
                "column": col,
                "valid_count": valid_count,
                "median": median_value,
            })

        if not numeric_candidates:
            raise ValueError("No numeric pitch/frequency values found in the uploaded file.")

        singing_range = [
            item for item in numeric_candidates
            if 50 <= item["median"] <= 1500
        ]

        if singing_range:
            freq_col = sorted(singing_range, key=lambda x: x["valid_count"], reverse=True)[0]["column"]
        else:
            freq_col = sorted(numeric_candidates, key=lambda x: x["valid_count"], reverse=True)[0]["column"]

    result = pd.DataFrame()
    result["frequency"] = pd.to_numeric(df[freq_col], errors="coerce")

    if time_col is not None:
        result["time"] = pd.to_numeric(df[time_col], errors="coerce")
    else:
        result["time"] = np.arange(len(result)) * 0.05

    result = result.dropna(subset=["frequency"])
    result = result[result["frequency"] > 0].copy()

    if result.empty:
        raise ValueError("No valid positive frequency values found in the uploaded file.")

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
        np.where(events["abs_error_cents"] >= 40, "Medium", "Low")
    )

    events = events[[
        "time",
        "note",
        "frequency",
        "target_frequency",
        "cents_error",
        "abs_error_cents",
        "event_type",
        "severity"
    ]].copy()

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
        1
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
