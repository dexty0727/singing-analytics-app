import tempfile
import pandas as pd
import streamlit as st
import plotly.express as px

from analyzer import analyze_pitch_file
from coach import generate_coach_dashboard, generate_practice_plan_from_history
from database import (
    save_analysis,
    compare_latest_to_previous,
    get_all_takes,
    get_all_songs,
    get_all_note_stats,
    delete_song
)


# ---------------------------------------------------
# Page setup
# ---------------------------------------------------

st.set_page_config(
    page_title="Singing Analytics Coach",
    page_icon="🎙️",
    layout="wide"
)


# ---------------------------------------------------
# Global styling
# ---------------------------------------------------

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2.5rem;
            padding-bottom: 2rem;
            max-width: 1200px;
        }

        .main-title {
            font-size: 2.1rem;
            font-weight: 800;
            line-height: 1.25;
            margin-top: 0.5rem;
            margin-bottom: 0.25rem;
            padding-top: 0.25rem;
        }

        .subtitle {
            color: #9ca3af;
            font-size: 1rem;
            margin-bottom: 1.2rem;
        }

        .section-card {
            background-color: #0f172a;
            border: 1px solid #334155;
            border-radius: 16px;
            padding: 18px;
            margin-bottom: 16px;
        }

        .insight-card {
            background: linear-gradient(135deg, #111827 0%, #1f2937 100%);
            border: 1px solid #374151;
            border-radius: 16px;
            padding: 18px;
            min-height: 145px;
            margin-bottom: 12px;
        }

        .insight-title {
            font-size: 0.9rem;
            color: #9ca3af;
            margin-bottom: 6px;
        }

        .insight-value {
            font-size: 1.35rem;
            font-weight: 800;
            color: #f9fafb;
            line-height: 1.25;
        }

        .insight-note {
            font-size: 0.85rem;
            color: #cbd5e1;
            margin-top: 8px;
            line-height: 1.4;
        }

        div[data-testid="stMetric"] {
            background-color: #111827;
            padding: 14px;
            border-radius: 14px;
            border: 1px solid #374151;
        }

        .takeaway-box {
            background-color: #0f172a;
            border: 1px solid #334155;
            border-radius: 10px;
            padding: 8px 10px;
            font-size: 0.85rem;
            margin-top: -8px;
            margin-bottom: 8px;
        }

        .small-muted {
            color: #9ca3af;
            font-size: 0.9rem;
        }

        .danger-box {
            background-color: #450a0a;
            border: 1px solid #991b1b;
            border-radius: 14px;
            padding: 14px;
            margin-top: 10px;
            margin-bottom: 10px;
        }
    </style>
    """,
    unsafe_allow_html=True
)


# ---------------------------------------------------
# Metric configuration
# ---------------------------------------------------

METRIC_CONFIG = {
    "score": {
        "label": "Pitch Accuracy",
        "better": "higher",
        "suffix": "%",
        "description": "How often your pitch was close to the target note."
    },
    "avg_error": {
        "label": "Avg Error",
        "better": "lower",
        "suffix": " cents",
        "description": "Average distance from the nearest note."
    },
    "median_error": {
        "label": "Median Error",
        "better": "lower",
        "suffix": " cents",
        "description": "Typical pitch error, less affected by extreme moments."
    },
    "within_20": {
        "label": "Within +/-20 Cents",
        "better": "higher",
        "suffix": "%",
        "description": "Strict pitch accuracy zone."
    },
    "within_30": {
        "label": "Within +/-30 Cents",
        "better": "higher",
        "suffix": "%",
        "description": "Practical pitch accuracy zone."
    },
    "wobble_score": {
        "label": "Wobble Score",
        "better": "higher",
        "suffix": "",
        "description": "How stable your held notes were."
    },
    "stable_percent": {
        "label": "Stable Notes",
        "better": "higher",
        "suffix": "%",
        "description": "Percent of time your pitch stayed steady."
    },
    "moderate_wobble_percent": {
        "label": "Moderate Wobble",
        "better": "lower",
        "suffix": "%",
        "description": "Percent of time with noticeable pitch movement."
    },
    "heavy_wobble_percent": {
        "label": "Heavy Wobble",
        "better": "lower",
        "suffix": "%",
        "description": "Percent of time with heavy pitch instability."
    },
    "sharp_percent": {
        "label": "Sharp Tendency",
        "better": "lower",
        "suffix": "%",
        "description": "How often your pitch went above the note."
    },
    "flat_percent": {
        "label": "Flat Tendency",
        "better": "lower",
        "suffix": "%",
        "description": "How often your pitch went below the note."
    },
}


DEFAULT_METRICS = [
    "score",
    "avg_error",
    "within_30",
    "wobble_score",
    "stable_percent",
    "sharp_percent",
    "flat_percent",
]


# ---------------------------------------------------
# Helpers
# ---------------------------------------------------

def format_value(value, suffix):
    if pd.isna(value):
        return "-"
    return f"{round(float(value), 1)}{suffix}"


def build_history_dataframe(all_takes):
    history_rows = []

    for take in all_takes:
        song = take.get("songs") or {}

        song_label = song.get("song_name")
        artist_label = song.get("artist")

        if artist_label:
            display_song = f"{song_label} - {artist_label}"
        else:
            display_song = song_label

        history_rows.append({
            "date": take.get("practice_date"),
            "song": song_label,
            "artist": artist_label,
            "song_display": display_song,
            "take": take.get("take_number"),

            "score": take.get("pitch_accuracy_score"),
            "avg_error": take.get("avg_error_cents"),
            "median_error": take.get("median_error_cents"),
            "within_20": take.get("percent_within_20_cents"),
            "within_30": take.get("percent_within_30_cents"),

            "wobble_score": take.get("wobble_score"),
            "stable_percent": take.get("stable_percent"),
            "moderate_wobble_percent": take.get("moderate_wobble_percent"),
            "heavy_wobble_percent": take.get("heavy_wobble_percent"),

            "sharp_percent": take.get("sharp_percent"),
            "flat_percent": take.get("flat_percent"),
        })

    df = pd.DataFrame(history_rows)

    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])

    return df


def make_compact_bar_chart(df, x_col, y_col, color_col, title, height=225):
    plot_df = df.copy()
    plot_df[y_col] = pd.to_numeric(plot_df[y_col], errors="coerce")
    plot_df = plot_df.dropna(subset=[y_col])

    fig = px.bar(
        plot_df,
        x=x_col,
        y=y_col,
        color=color_col,
        text=y_col,
        title=title,
    )

    fig.update_traces(
        texttemplate="%{text:.1f}",
        textposition="outside",
        cliponaxis=False,
    )

    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=42, b=18),
        showlegend=False,
        title=dict(font=dict(size=15)),
        xaxis_title=None,
        yaxis_title=None,
        bargap=0.35,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )

    fig.update_xaxes(
        tickangle=0,
        showgrid=False,
        automargin=True,
    )

    fig.update_yaxes(
        showgrid=True,
        automargin=True,
    )

    return fig


def show_metric_takeaway(df, metric):
    config = METRIC_CONFIG[metric]
    suffix = config["suffix"]
    better = config["better"]

    chart_data = df[["song_display", metric]].dropna()

    if chart_data.empty:
        st.caption("No data available.")
        return

    if better == "higher":
        best_row = chart_data.loc[chart_data[metric].idxmax()]
    else:
        best_row = chart_data.loc[chart_data[metric].idxmin()]

    best_song = best_row["song_display"]
    best_value = best_row[metric]

    st.markdown(
        f"""
        <div class="takeaway-box">
            Best: <b>{best_song}</b> at <b>{format_value(best_value, suffix)}</b>.
            <br>Rule: <b>{better}</b> is better.
        </div>
        """,
        unsafe_allow_html=True
    )


def show_progress_takeaway(progress_df, metric):
    config = METRIC_CONFIG[metric]
    suffix = config["suffix"]
    better = config["better"]

    metric_data = progress_df[metric].dropna()

    if len(metric_data) == 0:
        st.caption("No data available.")
        return

    if len(metric_data) == 1:
        st.markdown(
            f"""
            <div class="takeaway-box">
                Current value: <b>{format_value(metric_data.iloc[0], suffix)}</b>.
            </div>
            """,
            unsafe_allow_html=True
        )
        return

    first_value = metric_data.iloc[0]
    latest_value = metric_data.iloc[-1]
    change = latest_value - first_value

    improved = change > 0 if better == "higher" else change < 0

    if change == 0:
        message = "No change from first take to latest take."
    elif improved:
        message = f"Improved by <b>{format_value(abs(change), suffix)}</b>."
    else:
        message = f"Moved the wrong way by <b>{format_value(abs(change), suffix)}</b>."

    st.markdown(
        f"""
        <div class="takeaway-box">
            {message}
        </div>
        """,
        unsafe_allow_html=True
    )



def build_note_history_dataframe(all_note_stats):
    note_rows = []

    for row in all_note_stats:
        take = row.get("takes") or {}
        song = take.get("songs") or {}

        song_name = song.get("song_name")
        artist = song.get("artist")

        if artist:
            song_display = f"{song_name} - {artist}"
        else:
            song_display = song_name

        note_rows.append({
            "date": take.get("practice_date"),
            "song": song_name,
            "artist": artist,
            "song_display": song_display,
            "take": take.get("take_number"),
            "note": row.get("note"),
            "count": row.get("count"),
            "avg_error_cents": row.get("avg_error_cents"),
            "median_error_cents": row.get("median_error_cents"),
            "sharp_percent": row.get("sharp_percent"),
            "flat_percent": row.get("flat_percent"),
            "within_20_percent": row.get("within_20_percent"),
            "within_30_percent": row.get("within_30_percent"),
        })

    df = pd.DataFrame(note_rows)

    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
        numeric_cols = [
            "take",
            "count",
            "avg_error_cents",
            "median_error_cents",
            "sharp_percent",
            "flat_percent",
            "within_20_percent",
            "within_30_percent",
        ]

        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def render_recurring_note_weaknesses(note_history_df):
    st.subheader("Recurring Note Weaknesses")

    if note_history_df.empty:
        st.info("No note-level history yet. Save a few takes to unlock recurring note insights.")
        return

    weak_df = note_history_df.copy()
    weak_df["avg_error_cents"] = pd.to_numeric(weak_df["avg_error_cents"], errors="coerce")
    weak_df = weak_df.dropna(subset=["note", "avg_error_cents"])

    if weak_df.empty:
        st.info("No usable note-level weakness data yet.")
        return

    weak_df = weak_df[weak_df["avg_error_cents"] >= 25]

    if weak_df.empty:
        st.success("No recurring weak notes detected. Nice control.")
        return

    recurring = (
        weak_df
        .groupby("note")
        .agg(
            appearances=("note", "count"),
            avg_error_cents=("avg_error_cents", "mean"),
            worst_error_cents=("avg_error_cents", "max"),
            avg_sharp_percent=("sharp_percent", "mean"),
            avg_flat_percent=("flat_percent", "mean"),
            avg_within_30_percent=("within_30_percent", "mean"),
        )
        .reset_index()
    )

    recurring = recurring[recurring["appearances"] >= 2]
    recurring = recurring.sort_values(
        ["appearances", "avg_error_cents"],
        ascending=[False, False]
    )

    if recurring.empty:
        st.info("No note has repeated as a weak point across multiple takes yet.")
        return

    for col in [
        "avg_error_cents",
        "worst_error_cents",
        "avg_sharp_percent",
        "avg_flat_percent",
        "avg_within_30_percent",
    ]:
        recurring[col] = recurring[col].round(1)

    top_note = recurring.iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric("Main Weak Note", top_note["note"])
    c2.metric("Repeated In", f"{int(top_note['appearances'])} takes")
    c3.metric("Avg Error", f"{top_note['avg_error_cents']} cents")

    st.markdown(
        f"""
        <div class="takeaway-box">
            Practice focus: <b>{top_note["note"]}</b>.
            This note has repeated as a weak point across saved takes.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.dataframe(recurring, use_container_width=True)


def render_note_progress_analytics(note_history_df):
    st.subheader("Note Progress")

    if note_history_df.empty:
        st.info("No note-level history yet. Save a few takes to unlock note progress.")
        return

    filtered_note_df = note_history_df.copy()

    if "note" not in filtered_note_df.columns:
        st.info("No note column found in saved note stats.")
        return

    notes = sorted(filtered_note_df["note"].dropna().unique())

    if not notes:
        st.info("No notes available yet.")
        return

    selected_note = st.selectbox(
        "Select a note to track",
        notes
    )

    selected_note_df = filtered_note_df[
        filtered_note_df["note"] == selected_note
    ].copy()

    selected_note_df = selected_note_df.sort_values(["date", "take"])

    if selected_note_df.empty:
        st.info("No history for this note yet.")
        return

    selected_note_df["take_label"] = (
        selected_note_df["date"].dt.strftime("%b %d")
        + " | "
        + selected_note_df["song_display"].astype(str)
        + " | T"
        + selected_note_df["take"].astype(str)
    )

    c1, c2, c3, c4 = st.columns(4)

    latest = selected_note_df.iloc[-1]
    avg_error = selected_note_df["avg_error_cents"].mean()
    avg_sharp = selected_note_df["sharp_percent"].mean()
    avg_flat = selected_note_df["flat_percent"].mean()

    c1.metric("Selected Note", selected_note)
    c2.metric("Avg Error", f"{round(avg_error, 1)} cents")
    c3.metric("Sharp Tendency", f"{round(avg_sharp, 1)}%")
    c4.metric("Flat Tendency", f"{round(avg_flat, 1)}%")

    chart_metrics = {
        "avg_error_cents": "Average Error",
        "within_30_percent": "Within +/-30 Cents",
        "sharp_percent": "Sharp %",
        "flat_percent": "Flat %",
    }

    selected_note_metrics = st.multiselect(
        "Select note metrics",
        options=list(chart_metrics.keys()),
        default=["avg_error_cents", "within_30_percent"],
        format_func=lambda x: chart_metrics[x]
    )

    if selected_note_metrics:
        for i in range(0, len(selected_note_metrics), 2):
            cols = st.columns(2)

            for col, metric in zip(cols, selected_note_metrics[i:i + 2]):
                with col:
                    chart_df = selected_note_df[["take_label", metric]].dropna().copy()

                    if chart_df.empty:
                        st.info(f"No data available for {chart_metrics[metric]}.")
                        continue

                    fig = make_compact_bar_chart(
                        df=chart_df,
                        x_col="take_label",
                        y_col=metric,
                        color_col="take_label",
                        title=chart_metrics[metric],
                        height=260
                    )

                    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Note History Table")
    st.dataframe(selected_note_df, use_container_width=True)

    if len(selected_note_df) >= 2:
        first_error = selected_note_df["avg_error_cents"].dropna().iloc[0]
        latest_error = selected_note_df["avg_error_cents"].dropna().iloc[-1]
        change = round(latest_error - first_error, 1)

        if change < 0:
            st.success(f"{selected_note} improved by {abs(change)} cents from first saved take to latest.")
        elif change > 0:
            st.warning(f"{selected_note} worsened by {change} cents from first saved take to latest.")
        else:
            st.info(f"{selected_note} stayed the same from first saved take to latest.")


def render_summary_cards(history_df):
    if history_df.empty:
        return

    total_takes = len(history_df)
    total_songs = history_df["song_display"].nunique()
    avg_score = history_df["score"].mean()
    avg_error = history_df["avg_error"].mean()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Takes", total_takes)
    c2.metric("Songs Tracked", total_songs)
    c3.metric("Avg Pitch Accuracy", f"{round(avg_score, 1)}%")
    c4.metric("Avg Error", f"{round(avg_error, 1)} cents")


def render_smart_coach(history_df):
    st.subheader("Coach Dashboard")

    coach_data = generate_coach_dashboard(history_df)

    summary_cards = coach_data.get("summary", [])
    practice_plan = coach_data.get("practice_plan", {})

    if not summary_cards:
        st.info("No coach insights available yet.")
        return

    st.markdown("### Performance Insights")

    for i in range(0, len(summary_cards), 3):
        cols = st.columns(3)

        for col, card in zip(cols, summary_cards[i:i + 3]):
            with col:
                title = card.get("title", "Insight")
                status = card.get("status", "-")
                message = card.get("message", "")

                st.markdown(
                    f"""
                    <div class="insight-card">
                        <div class="insight-title">{title}</div>
                        <div class="insight-value">{status}</div>
                        <div class="insight-note">{message}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    st.divider()

    st.markdown("### Practice Plan")

    plan_status = practice_plan.get("status", "Plan")
    items = practice_plan.get("items", [])

    st.markdown(
        f"""
        <div class="section-card">
            <h4>{plan_status}</h4>
            <p class="small-muted">Based on your recent saved takes.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    for i, item in enumerate(items, start=1):
        st.write(f"**{i}.** {item}")




def render_practice_plan_generator(history_df, note_history_df):
    st.subheader("Practice Plan Generator")

    if history_df.empty:
        st.info("Save at least one take to generate a practice plan.")
        return

    plan = generate_practice_plan_from_history(history_df, note_history_df)

    focus_note = plan.get("focus_note")
    focus_issue = plan.get("focus_issue")
    plan_status = plan.get("status", "Practice Plan")
    reason = plan.get("reason", "")
    routine = plan.get("routine", [])
    next_measure = plan.get("next_measure", "")

    st.markdown(
        f"""
        <div class="section-card">
            <h3>{plan_status}</h3>
            <p class="small-muted">{reason}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Today's Focus Note", focus_note or "General Control")
    c2.metric("Main Issue", focus_issue or "Consistency")
    c3.metric("Plan Length", plan.get("duration", "10 minutes"))

    st.divider()

    st.markdown("### 10-Minute Practice Routine")

    if routine:
        for i, item in enumerate(routine, start=1):
            title = item.get("title", f"Step {i}")
            duration = item.get("duration", "-")
            instruction = item.get("instruction", "")
            why = item.get("why", "")

            st.markdown(
                f"""
                <div class="insight-card">
                    <div class="insight-title">Step {i} · {duration}</div>
                    <div class="insight-value">{title}</div>
                    <div class="insight-note">{instruction}</div>
                    <div class="insight-note"><b>Why:</b> {why}</div>
                </div>
                """,
                unsafe_allow_html=True
            )
    else:
        st.info("No routine generated yet.")

    st.divider()

    st.markdown("### What To Measure In Your Next Take")

    st.markdown(
        f"""
        <div class="takeaway-box">
            {next_measure}
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### Coach Notes")

    for note in plan.get("coach_notes", []):
        st.write(f"- {note}")


# ---------------------------------------------------
# Header
# ---------------------------------------------------

st.markdown('<div class="main-title">🎙️ Singing Analytics Coach</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">A personal vocal performance dashboard for pitch accuracy, stability, progress tracking, and coaching insights.</div>',
    unsafe_allow_html=True
)


# ---------------------------------------------------
# Load saved history
# ---------------------------------------------------

all_takes = get_all_takes()
history_df = build_history_dataframe(all_takes) if all_takes else pd.DataFrame()
all_note_stats = get_all_note_stats()
note_history_df = build_note_history_dataframe(all_note_stats) if all_note_stats else pd.DataFrame()


# ---------------------------------------------------
# Sidebar global filters
# ---------------------------------------------------

with st.sidebar:
    st.header("Global Filters")

    if not history_df.empty:
        all_song_options = sorted(history_df["song_display"].dropna().unique())

        selected_song_displays_global = st.multiselect(
            "Songs",
            options=all_song_options,
            default=all_song_options
        )

        selected_metrics_global = st.multiselect(
            "Metrics",
            options=list(METRIC_CONFIG.keys()),
            default=DEFAULT_METRICS,
            format_func=lambda x: METRIC_CONFIG[x]["label"]
        )

        min_date = history_df["date"].min().date()
        max_date = history_df["date"].max().date()

        selected_date_range = st.date_input(
            "Date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date
        )
    else:
        selected_song_displays_global = []
        selected_metrics_global = DEFAULT_METRICS
        selected_date_range = None

        st.info("No history yet. Upload and analyze your first take.")


# ---------------------------------------------------
# Tabs
# ---------------------------------------------------

tab_upload, tab_coach, tab_practice, tab_progress, tab_manager = st.tabs(
    [
        "📤 Upload & Analyze",
        "🧠 Coach Dashboard",
        "🗓️ Practice Plan",
        "📊 Progress Analytics",
        "🗂️ Song Manager"
    ]
)


# ---------------------------------------------------
# Tab 1: Upload & Analyze
# ---------------------------------------------------

with tab_upload:
    st.subheader("Upload & Analyze")

    uploaded_file = st.file_uploader(
        "Upload pitch data file",
        type=["txt", "csv"]
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        song_name = st.text_input("Song name")

    with col2:
        artist_name = st.text_input("Artist name optional")

    with col3:
        take_number = st.number_input("Take number", min_value=1, value=1, step=1)

    practice_date = st.date_input("Practice date")

    if uploaded_file is not None:
        st.success("File uploaded successfully.")

        if st.button("Analyze Performance", type="primary"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            report = analyze_pitch_file(tmp_path)

            if song_name.strip():
                saved_take = save_analysis(
                    song_name=song_name,
                    artist=artist_name,
                    practice_date=practice_date,
                    take_number=take_number,
                    file_name=uploaded_file.name,
                    report=report
                )

                st.success(f"Saved to database as take ID: {saved_take['id']}")

                comparison = compare_latest_to_previous(song_name, artist_name)

                if comparison:
                    st.subheader("Compared to Previous Take")

                    c1, c2, c3, c4 = st.columns(4)

                    c1.metric(
                        "Pitch Accuracy Change",
                        f"{comparison['pitch_accuracy_change']}%"
                    )

                    c2.metric(
                        "Avg Error Change",
                        f"{comparison['avg_error_change']} cents"
                    )

                    c3.metric(
                        "Wobble Score Change",
                        f"{comparison['wobble_score_change']}"
                    )

                    c4.metric(
                        "Stable % Change",
                        f"{comparison['stable_percent_change']}%"
                    )

                    if comparison["pitch_accuracy_change"] > 0:
                        st.success("Nice. Your pitch accuracy improved compared to the previous take.")
                    elif comparison["pitch_accuracy_change"] < 0:
                        st.warning("Pitch accuracy dropped compared to the previous take. Check the sharp/flat events below.")
                    else:
                        st.info("Pitch accuracy stayed the same compared to the previous take.")
                else:
                    st.info("This is the first saved take for this song, so there is no previous take to compare yet.")
            else:
                st.warning("Enter a song name to save this analysis to the database.")

            summary = report["summary"]
            note_stats = report["note_stats"]
            pitch_events = report["pitch_events"]
            coach_tips = report["coach_tips"]

            st.divider()

            st.subheader("Latest Analysis Report")

            metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

            metric_col1.metric(
                "Pitch Accuracy",
                f"{summary.get('pitch_accuracy_score', 0)}%"
            )

            metric_col2.metric(
                "Avg Error",
                f"{summary.get('avg_error_cents', 0)} cents"
            )

            metric_col3.metric(
                "Within +/-30 cents",
                f"{summary.get('percent_within_30_cents', 0)}%"
            )

            metric_col4.metric(
                "Wobble Score",
                f"{summary.get('wobble_score', 0)}"
            )

            sharp_col, flat_col, range_col = st.columns(3)

            sharp_col.metric(
                "Sharp %",
                f"{summary.get('sharp_percent', 0)}%"
            )

            flat_col.metric(
                "Flat %",
                f"{summary.get('flat_percent', 0)}%"
            )

            range_col.metric(
                "Vocal Range",
                f"{summary.get('vocal_range_low', '-') } to {summary.get('vocal_range_high', '-')}"
            )

            stability_col1, stability_col2, stability_col3 = st.columns(3)

            stability_col1.metric(
                "Stable",
                f"{summary.get('stable_percent', 0)}%"
            )

            stability_col2.metric(
                "Moderate Wobble",
                f"{summary.get('moderate_wobble_percent', 0)}%"
            )

            stability_col3.metric(
                "Heavy Wobble",
                f"{summary.get('heavy_wobble_percent', 0)}%"
            )

            st.divider()

            subtab_tips, subtab_events, subtab_notes = st.tabs(
                ["Coach Tips", "Sharp / Flat Events", "Note Breakdown"]
            )

            with subtab_tips:
                for i, tip in enumerate(coach_tips, start=1):
                    st.write(f"**{i}.** {tip}")

            with subtab_events:
                if pitch_events:
                    events_df = pd.DataFrame(pitch_events)
                    st.dataframe(events_df, use_container_width=True)
                else:
                    st.info("No significant sharp or flat events detected.")

            with subtab_notes:
                if note_stats:
                    note_df = pd.DataFrame(note_stats)
                    st.dataframe(note_df, use_container_width=True)
                else:
                    st.info("No note stats available.")
    else:
        st.info("Upload a pitch data file to begin.")


# ---------------------------------------------------
# Tab 2: Coach Dashboard
# ---------------------------------------------------

with tab_coach:
    if not history_df.empty:
        render_summary_cards(history_df)
        st.divider()

    render_smart_coach(history_df)
    st.divider()
    render_recurring_note_weaknesses(note_history_df)




# ---------------------------------------------------
# Tab 3: Practice Plan Generator
# ---------------------------------------------------

with tab_practice:
    render_practice_plan_generator(history_df, note_history_df)


# ---------------------------------------------------
# Tab 4: Progress Analytics
# ---------------------------------------------------

with tab_progress:
    st.subheader("Progress Analytics")

    if history_df.empty:
        st.info("No saved takes yet. Analyze and save your first performance.")
    else:
        filtered_df = history_df.copy()

        if selected_song_displays_global:
            filtered_df = filtered_df[
                filtered_df["song_display"].isin(selected_song_displays_global)
            ]

        if selected_date_range and isinstance(selected_date_range, tuple) and len(selected_date_range) == 2:
            start_date, end_date = selected_date_range
            filtered_df = filtered_df[
                (filtered_df["date"].dt.date >= start_date)
                & (filtered_df["date"].dt.date <= end_date)
            ]

        if filtered_df.empty:
            st.warning("No takes found for the selected filters.")
        else:
            render_summary_cards(filtered_df)

            analytics_tab1, analytics_tab2, analytics_tab3, analytics_tab4 = st.tabs(
                ["Latest Comparison", "Song Progress", "Note Progress", "Saved Takes"]
            )

            with analytics_tab1:
                st.subheader("Latest Take Comparison")

                selected_metrics = selected_metrics_global or DEFAULT_METRICS

                latest_by_song = (
                    filtered_df
                    .sort_values(["song_display", "date", "take"])
                    .groupby("song_display")
                    .tail(1)
                    .copy()
                )

                st.caption("Each chart compares the latest saved take for each selected song.")

                for i in range(0, len(selected_metrics), 3):
                    cols = st.columns(3)

                    for col, metric in zip(cols, selected_metrics[i:i + 3]):
                        with col:
                            config = METRIC_CONFIG[metric]
                            label = config["label"]

                            chart_df = latest_by_song[["song_display", metric]].dropna().copy()

                            if chart_df.empty:
                                st.info(f"No data available for {label}.")
                                continue

                            fig = make_compact_bar_chart(
                                df=chart_df,
                                x_col="song_display",
                                y_col=metric,
                                color_col="song_display",
                                title=label,
                                height=225
                            )

                            st.plotly_chart(fig, use_container_width=True)
                            show_metric_takeaway(chart_df, metric)

            with analytics_tab2:
                st.subheader("Detailed Progress by Song")

                selected_single_song = st.selectbox(
                    "Select one song",
                    sorted(filtered_df["song_display"].dropna().unique())
                )

                song_df = filtered_df[filtered_df["song_display"] == selected_single_song].copy()

                if len(song_df) >= 1:
                    song_df = song_df.sort_values(["date", "take"])
                    song_df["take_label"] = (
                        song_df["date"].dt.strftime("%b %d")
                        + " | T"
                        + song_df["take"].astype(str)
                    )

                    detail_metrics = st.multiselect(
                        "Select progress metrics",
                        options=list(METRIC_CONFIG.keys()),
                        default=[
                            "score",
                            "avg_error",
                            "wobble_score",
                            "stable_percent"
                        ],
                        format_func=lambda x: METRIC_CONFIG[x]["label"]
                    )

                    if detail_metrics:
                        st.caption("Each chart shows how this song changed across takes.")

                        for i in range(0, len(detail_metrics), 3):
                            cols = st.columns(3)

                            for col, metric in zip(cols, detail_metrics[i:i + 3]):
                                with col:
                                    config = METRIC_CONFIG[metric]
                                    label = config["label"]

                                    progress_df = song_df[["take_label", metric]].dropna().copy()

                                    if progress_df.empty:
                                        st.info(f"No data available for {label}.")
                                        continue

                                    fig = make_compact_bar_chart(
                                        df=progress_df,
                                        x_col="take_label",
                                        y_col=metric,
                                        color_col="take_label",
                                        title=label,
                                        height=225
                                    )

                                    st.plotly_chart(fig, use_container_width=True)
                                    show_progress_takeaway(progress_df, metric)
                    else:
                        st.warning("Select at least one metric for detailed progress.")

            with analytics_tab3:
                render_note_progress_analytics(note_history_df)

            with analytics_tab4:
                st.subheader("Saved Takes")
                st.dataframe(filtered_df, use_container_width=True)


# ---------------------------------------------------
# Tab 5: Song Manager
# ---------------------------------------------------

with tab_manager:
    st.subheader("Song Manager")

    songs = get_all_songs()

    if songs:
        songs_df = pd.DataFrame(songs)

        manager_tab1, manager_tab2 = st.tabs(["All Songs", "Delete Song"])

        with manager_tab1:
            st.dataframe(songs_df, use_container_width=True)

        with manager_tab2:
            st.markdown(
                """
                <div class="danger-box">
                    <b>Warning:</b> Deleting a song will also delete all takes, note stats,
                    and pitch events for that song.
                </div>
                """,
                unsafe_allow_html=True
            )

            song_options = {}

            for song in songs:
                if song.get("artist"):
                    label = f"{song['song_name']} - {song['artist']} | ID: {song['id']}"
                else:
                    label = f"{song['song_name']} | ID: {song['id']}"

                song_options[label] = song["id"]

            selected_delete_song = st.selectbox(
                "Select a song to delete",
                options=list(song_options.keys())
            )

            confirm_delete = st.checkbox("I understand. Delete this song permanently.")

            if st.button("Delete Selected Song", type="primary"):
                if confirm_delete:
                    delete_song(song_options[selected_delete_song])
                    st.success("Song deleted successfully.")
                    st.rerun()
                else:
                    st.error("Please tick the confirmation checkbox before deleting.")
    else:
        st.info("No songs available to manage.")
