# analyzer.py
"""
Analyzer for Singing Analytics Coach.

This file supports the exact previous UI, which calls:

    analyze_pitch_file(file_path)

Expected uploaded file:
- .txt or .csv
- should contain pitch/frequency data

Supported columns if CSV:
- time, frequency
- time, pitch
- timestamp, frequency
- seconds, frequency
- note/frequency optional

If the file is a simple TXT with one value per line, each line is treated as a frequency.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd


NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def frequency_to_midi(freq):
    if freq is None or freq <= 0 or pd.isna(freq):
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


def load_pitch_file(file_path):
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".csv":
        df = pd.read_csv(path)
    else:
        # Try CSV first even for txt, then fallback to simple one-column text.
        try:
            df = pd.read_csv(path)
            if df.shape[1] == 1:
                first_col = df.columns[0]
                # If the header is actually data, reload without header.
                try:
                    float(first_col)
                    df = pd.read_csv(path, header=None)
                except Exception:
                    pass
        except Exception:
            df = pd.read_csv(path, header=None)

    df.columns = [str(c).strip().lower() for c in df.columns]

    time_col = None
    freq_col = None

    for candidate in ["time", "timestamp", "seconds", "sec", "t"]:
        if candidate in df.columns:
            time_col = candidate
            break

    for candidate in ["frequency", "freq", "pitch", "hz", "f0"]:
        if candidate in df.columns:
            freq_col = candidate
            break

    if freq_col is None:
        # Use the first numeric-looking column.
        for col in df.columns:
            numeric = pd.to_numeric(df[col], errors="coerce")
            if numeric.notna().sum() > 0:
                freq_col = col
                break

    if freq_col is None:
        raise ValueError("Could not find a frequency/pitch column in the uploaded file.")

    result = pd.DataFrame()
    result["frequency"] = pd.to_numeric(df[freq_col], errors="coerce")
    result = result.dropna(subset=["frequency"])
    result = result[result["frequency"] > 0].copy()

    if time_col is not None:
        result["time"] = pd.to_numeric(df.loc[result.index, time_col], errors="coerce")
    else:
        result["time"] = np.arange(len(result)) * 0.05

    result["time"] = result["time"].fillna(method="ffill").fillna(0)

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

    # Score blends strict and practical accuracy with average error.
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
