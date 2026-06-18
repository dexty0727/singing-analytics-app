# coach.py
"""
Coach logic for Singing Analytics Coach.

Functions used by app.py:
- generate_coach_dashboard(history_df)
- generate_practice_plan_from_history(history_df, note_history_df)

This keeps the structured UI contract and adds a daily practice plan generator.
"""

import pandas as pd


def _safe_latest(df, column):
    if df is None or df.empty or column not in df.columns:
        return None

    values = pd.to_numeric(df[column], errors="coerce").dropna()

    if values.empty:
        return None

    return float(values.iloc[-1])


def _safe_mean(df, column):
    if df is None or df.empty or column not in df.columns:
        return None

    values = pd.to_numeric(df[column], errors="coerce").dropna()

    if values.empty:
        return None

    return float(values.mean())


def _safe_change(df, column):
    if df is None or df.empty or column not in df.columns:
        return None

    values = pd.to_numeric(df[column], errors="coerce").dropna()

    if len(values) < 2:
        return None

    return float(values.iloc[-1] - values.iloc[0])


def _sort_history(df):
    if df is None or df.empty:
        return pd.DataFrame()

    df = df.copy()

    if "date" in df.columns:
        sort_cols = ["date"]
        if "take" in df.columns:
            sort_cols.append("take")
        df = df.sort_values(sort_cols)

    return df


def _trend_message(df, column, higher_is_better=True):
    change = _safe_change(df, column)

    if change is None:
        return "Need more takes to detect a trend."

    improved = change > 0 if higher_is_better else change < 0

    if abs(change) < 0.1:
        return "No major movement yet."

    if improved:
        return f"Improved by {round(abs(change), 1)} from first take to latest take."

    return f"Moved the wrong way by {round(abs(change), 1)} from first take to latest take."


def _get_recent_df(df, max_rows=5):
    df = _sort_history(df)

    if df.empty:
        return df

    return df.tail(max_rows)


def generate_coach_dashboard(history_df):
    if history_df is None or history_df.empty:
        return {
            "summary": [],
            "practice_plan": {
                "status": "No plan yet",
                "items": ["Upload and save your first take to unlock your coach dashboard."]
            }
        }

    df = _sort_history(history_df)
    recent_df = _get_recent_df(df)

    latest_score = _safe_latest(df, "score")
    avg_error = _safe_mean(df, "avg_error")
    recent_avg_error = _safe_mean(recent_df, "avg_error")

    sharp_percent = _safe_mean(df, "sharp_percent")
    flat_percent = _safe_mean(df, "flat_percent")

    recent_sharp_percent = _safe_mean(recent_df, "sharp_percent")
    recent_flat_percent = _safe_mean(recent_df, "flat_percent")

    stable_percent = _safe_mean(df, "stable_percent")
    wobble_score = _safe_mean(df, "wobble_score")
    recent_stable_percent = _safe_mean(recent_df, "stable_percent")
    recent_avg_score = _safe_mean(recent_df, "score")

    summary = []

    if latest_score is not None:
        if latest_score >= 85:
            status = "Strong"
            message = "Your latest pitch accuracy is in a strong zone. Keep polishing consistency."
        elif latest_score >= 70:
            status = "Good Base"
            message = "Your pitch control has a good base. Focus on repeat weak spots."
        else:
            status = "Needs Focus"
            message = "Pitch accuracy needs focused work. Practice smaller sections before full takes."

        trend = _trend_message(df, "score", higher_is_better=True)
        message = f"{message} {trend}"

        if recent_avg_score is not None:
            message += f" Recent average: {round(recent_avg_score, 1)}%."

        summary.append({
            "title": "Pitch Accuracy",
            "status": status,
            "message": message
        })

    if avg_error is not None:
        if avg_error <= 20:
            status = "Centered"
            message = "Your average pitch error is low. Your notes are landing close to center."
        elif avg_error <= 35:
            status = "Close"
            message = "You are close, but some notes still drift. Practice with a tuner."
        else:
            status = "Drifting"
            message = "Average error is high. Focus on slow note matching and clean starts."

        trend = _trend_message(df, "avg_error", higher_is_better=False)
        message = f"{message} {trend}"

        if recent_avg_error is not None:
            message += f" Recent average error: {round(recent_avg_error, 1)} cents."

        summary.append({
            "title": "Pitch Error",
            "status": status,
            "message": message
        })

    if stable_percent is not None:
        if stable_percent >= 75:
            status = "Stable"
            message = "Your held notes are mostly steady."
        elif stable_percent >= 55:
            status = "Moderate"
            message = "Some sustained notes wobble. Add breath-control drills."
        else:
            status = "Unstable"
            message = "Pitch stability needs work. Practice holding one comfortable note for 4 seconds."

        if recent_stable_percent is not None:
            message += f" Recent stability average: {round(recent_stable_percent, 1)}%."

        summary.append({
            "title": "Vocal Stability",
            "status": status,
            "message": message
        })

    if sharp_percent is not None and flat_percent is not None:
        difference = abs(sharp_percent - flat_percent)

        if difference < 8:
            status = "Balanced"
            message = "Your sharp and flat tendencies are fairly balanced."
        elif sharp_percent > flat_percent:
            status = "Sharp Lean"
            message = "You tend to sing sharp. Relax the jaw and reduce vocal pressure."
        else:
            status = "Flat Lean"
            message = "You tend to sing flat. Add breath support and aim slightly higher into the note."

        if recent_sharp_percent is not None and recent_flat_percent is not None:
            message += f" Recent sharp/flat split: {round(recent_sharp_percent, 1)}% sharp, {round(recent_flat_percent, 1)}% flat."

        summary.append({
            "title": "Sharp / Flat Tendency",
            "status": status,
            "message": message
        })

    if wobble_score is not None:
        if wobble_score >= 80:
            status = "Controlled"
            message = "Your pitch movement is controlled across saved takes."
        elif wobble_score >= 60:
            status = "Watch"
            message = "There is noticeable wobble. Work on steady airflow."
        else:
            status = "High Wobble"
            message = "Heavy pitch movement is showing up. Keep volume softer during drills."

        summary.append({
            "title": "Wobble Control",
            "status": status,
            "message": message
        })

    score_change = _safe_change(df, "score")
    error_change = _safe_change(df, "avg_error")

    if score_change is not None or error_change is not None:
        if score_change is not None and score_change > 0 and error_change is not None and error_change < 0:
            status = "Improving"
            message = "Your accuracy is going up while pitch error is going down. That is the strongest progress pattern."
        elif score_change is not None and score_change < 0 and error_change is not None and error_change > 0:
            status = "Regression"
            message = "Accuracy is dropping and error is rising. Revisit slow practice before full takes."
        else:
            status = "Mixed"
            message = "Some metrics improved and others did not. Focus on one measurable target this week."

        summary.append({
            "title": "Progress Pattern",
            "status": status,
            "message": message
        })

    items = []

    if recent_avg_error is not None and recent_avg_error > 30:
        items.append("5 minutes: Play one note, listen for 2 seconds, then sing it softly until it feels centered.")

    if recent_flat_percent is not None and recent_sharp_percent is not None:
        if recent_flat_percent > recent_sharp_percent + 10:
            items.append("5 minutes: Pitch lift drill. Start slightly below the note and gently rise into the center.")
        elif recent_sharp_percent > recent_flat_percent + 10:
            items.append("5 minutes: Relaxed landing drill. Sing softer and reduce pressure on note starts.")

    if recent_stable_percent is not None and recent_stable_percent < 65:
        items.append("7 minutes: Sustain drill. Hold a comfortable note for 4 seconds without drifting.")

    if latest_score is not None and latest_score < 75:
        items.append("8 minutes: Slow section practice. Sing only 2 lines at a time at 70% speed.")

    if score_change is not None and score_change < 0:
        items.append("5 minutes: Repeat your best previous take section and compare it against today's version.")

    if not items:
        items.append("10 minutes: Sing one full take while focusing on relaxed breathing and clean note starts.")
        items.append("5 minutes: Repeat your best section to lock in consistency.")

    if latest_score is not None and latest_score >= 85:
        plan_status = "Maintain & Polish"
    elif latest_score is not None and latest_score >= 70:
        plan_status = "Build Consistency"
    else:
        plan_status = "Accuracy Reset"

    return {
        "summary": summary,
        "practice_plan": {
            "status": plan_status,
            "items": items[:6]
        }
    }


def _find_focus_note(note_history_df):
    if note_history_df is None or note_history_df.empty:
        return None, None

    df = note_history_df.copy()

    required_cols = ["note", "avg_error_cents"]
    for col in required_cols:
        if col not in df.columns:
            return None, None

    df["avg_error_cents"] = pd.to_numeric(df["avg_error_cents"], errors="coerce")
    df = df.dropna(subset=["note", "avg_error_cents"])

    if df.empty:
        return None, None

    weak_df = df[df["avg_error_cents"] >= 25].copy()

    if weak_df.empty:
        return None, None

    grouped = (
        weak_df
        .groupby("note")
        .agg(
            appearances=("note", "count"),
            avg_error_cents=("avg_error_cents", "mean"),
            worst_error_cents=("avg_error_cents", "max"),
            sharp_percent=("sharp_percent", "mean"),
            flat_percent=("flat_percent", "mean"),
            within_30_percent=("within_30_percent", "mean"),
        )
        .reset_index()
    )

    grouped = grouped.sort_values(
        ["appearances", "avg_error_cents", "worst_error_cents"],
        ascending=[False, False, False]
    )

    if grouped.empty:
        return None, None

    top = grouped.iloc[0].to_dict()

    tendency = "center"
    sharp = top.get("sharp_percent")
    flat = top.get("flat_percent")

    try:
        sharp = float(sharp)
        flat = float(flat)

        if sharp > flat + 10:
            tendency = "sharp"
        elif flat > sharp + 10:
            tendency = "flat"
    except Exception:
        tendency = "center"

    top["tendency"] = tendency

    return top.get("note"), top


def _find_focus_issue(history_df):
    df = _get_recent_df(history_df)

    if df.empty:
        return "Consistency", "No issue yet"

    avg_error = _safe_mean(df, "avg_error")
    stable = _safe_mean(df, "stable_percent")
    sharp = _safe_mean(df, "sharp_percent")
    flat = _safe_mean(df, "flat_percent")
    score = _safe_latest(df, "score")

    if avg_error is not None and avg_error > 35:
        return "Pitch Accuracy", "Average pitch error is high in recent takes."

    if stable is not None and stable < 60:
        return "Stability", "Sustained notes are not stable enough yet."

    if sharp is not None and flat is not None:
        if sharp > flat + 12:
            return "Sharp Tendency", "You are leaning sharp in recent takes."
        if flat > sharp + 12:
            return "Flat Tendency", "You are leaning flat in recent takes."

    if score is not None and score < 75:
        return "Section Control", "Overall score needs slow section practice."

    return "Consistency", "Your main job is to repeat good takes more consistently."


def generate_practice_plan_from_history(history_df, note_history_df=None):
    """
    Generates a practical 10-minute plan from saved history and note stats.
    """

    if history_df is None or history_df.empty:
        return {
            "status": "No Practice Plan Yet",
            "duration": "10 minutes",
            "focus_note": None,
            "focus_issue": None,
            "reason": "Save at least one take to generate a personalized plan.",
            "routine": [
                {
                    "title": "Record First Take",
                    "duration": "10 minutes",
                    "instruction": "Upload and analyze one pitch file so the app can learn your current baseline.",
                    "why": "The coach needs data before it can create a smart plan."
                }
            ],
            "next_measure": "Save your first take and check pitch accuracy, average error, and note stats.",
            "coach_notes": ["Start simple. One clean saved take is enough to begin."]
        }

    df = _sort_history(history_df)
    recent_df = _get_recent_df(df)

    focus_note, focus_note_data = _find_focus_note(note_history_df)
    focus_issue, issue_reason = _find_focus_issue(recent_df)

    latest_score = _safe_latest(df, "score")
    recent_avg_error = _safe_mean(recent_df, "avg_error")
    recent_stable = _safe_mean(recent_df, "stable_percent")
    recent_sharp = _safe_mean(recent_df, "sharp_percent")
    recent_flat = _safe_mean(recent_df, "flat_percent")

    routine = []

    routine.append({
        "title": "Gentle Vocal Warmup",
        "duration": "2 minutes",
        "instruction": "Hum softly on a comfortable pitch. Keep your jaw loose and breathing easy.",
        "why": "A relaxed voice lands notes more accurately."
    })

    if focus_note:
        tendency = (focus_note_data or {}).get("tendency", "center")

        if tendency == "flat":
            drill = f"Sing {focus_note} softly, then aim slightly higher before settling into the center."
            why = f"{focus_note} is repeatedly flat or high-error across saved takes."
        elif tendency == "sharp":
            drill = f"Sing {focus_note} softly at lower volume. Avoid pushing air or squeezing the throat."
            why = f"{focus_note} is repeatedly sharp or high-error across saved takes."
        else:
            drill = f"Play {focus_note}, listen for 2 seconds, then sing it. Repeat 5 times."
            why = f"{focus_note} appears as a recurring weak note."

        routine.append({
            "title": f"Focus Note Drill: {focus_note}",
            "duration": "3 minutes",
            "instruction": drill,
            "why": why
        })
    elif recent_avg_error is not None and recent_avg_error > 30:
        routine.append({
            "title": "Pitch Matching Drill",
            "duration": "3 minutes",
            "instruction": "Play one comfortable note, listen, then match it softly. Repeat with 3 nearby notes.",
            "why": "Your recent average pitch error is high."
        })
    else:
        routine.append({
            "title": "Clean Note Starts",
            "duration": "3 minutes",
            "instruction": "Sing short notes gently. Start each note cleanly without sliding too much.",
            "why": "Clean starts improve pitch consistency."
        })

    if focus_issue == "Stability" or (recent_stable is not None and recent_stable < 65):
        routine.append({
            "title": "Sustain Stability Drill",
            "duration": "2 minutes",
            "instruction": "Hold one comfortable note for 4 seconds. Keep the pitch steady from start to finish.",
            "why": "Your recent takes show pitch wobble or low stability."
        })
    elif focus_issue == "Sharp Tendency":
        routine.append({
            "title": "Relaxed Landing Drill",
            "duration": "2 minutes",
            "instruction": "Sing the same phrase at 70% volume. Keep the throat relaxed and avoid pushing.",
            "why": "Sharp notes often come from too much pressure."
        })
    elif focus_issue == "Flat Tendency":
        routine.append({
            "title": "Lift Into The Note",
            "duration": "2 minutes",
            "instruction": "Start gently below the note and lift into the center without shouting.",
            "why": "Flat notes often need better support and clearer pitch aim."
        })
    else:
        routine.append({
            "title": "Phrase Control Drill",
            "duration": "2 minutes",
            "instruction": "Pick one difficult song line and sing it slowly three times.",
            "why": "Short sections build control faster than full-song repetition."
        })

    routine.append({
        "title": "Mini Performance Take",
        "duration": "3 minutes",
        "instruction": "Record one short take of the same section. Save it with the next take number.",
        "why": "The coach improves when you measure the same section repeatedly."
    })

    if focus_note:
        reason = f"Today's plan focuses on {focus_note} because it appears as a recurring weak note."
        next_measure = f"In your next take, check whether {focus_note}'s average error goes down and within +/-30 cents goes up."
    else:
        reason = f"Today's plan focuses on {focus_issue}. {issue_reason}"
        next_measure = "In your next take, check pitch accuracy, average error, stability, and sharp/flat tendency."

    if latest_score is not None and latest_score >= 85:
        status = "Maintain & Polish"
    elif latest_score is not None and latest_score >= 70:
        status = "Build Consistency"
    else:
        status = "Accuracy Reset"

    coach_notes = []

    if recent_avg_error is not None:
        coach_notes.append(f"Recent average error: {round(recent_avg_error, 1)} cents.")

    if recent_stable is not None:
        coach_notes.append(f"Recent stability: {round(recent_stable, 1)}%.")

    if recent_sharp is not None and recent_flat is not None:
        coach_notes.append(f"Recent tendency: {round(recent_sharp, 1)}% sharp and {round(recent_flat, 1)}% flat.")

    if focus_note_data:
        appearances = focus_note_data.get("appearances")
        avg_error = focus_note_data.get("avg_error_cents")
        if appearances and avg_error:
            coach_notes.append(f"{focus_note} appeared as a weak note in {int(appearances)} saved note records with {round(float(avg_error), 1)} cents average error.")

    return {
        "status": status,
        "duration": "10 minutes",
        "focus_note": focus_note,
        "focus_issue": focus_issue,
        "reason": reason,
        "routine": routine,
        "next_measure": next_measure,
        "coach_notes": coach_notes
    }
