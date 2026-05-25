from __future__ import annotations

import os
import random
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine


ROOT = Path(__file__).parent
SCHEMA_PATH = ROOT / "sql" / "schema.sql"
DEFAULT_DATABASE_URL = "postgresql+psycopg://clinical:clinical@localhost:5432/clinical_research"

PHASE_ORDER = ["Phase I", "Phase I/II", "Phase II", "Phase III", "Phase IV"]
TRIAL_STATUS_ORDER = ["Startup", "Recruiting", "Active", "Follow-up", "Closeout"]
SEVERITY_ORDER = ["Mild", "Moderate", "Severe", "Life-threatening"]
SEVERITY_COLORS = {
    "Mild": "#0f766e",
    "Moderate": "#d97706",
    "Severe": "#dc2626",
    "Life-threatening": "#7f1d1d",
}
STATUS_COLORS = {
    "Startup": "#64748b",
    "Recruiting": "#2563eb",
    "Active": "#0f766e",
    "Follow-up": "#7c3aed",
    "Closeout": "#be123c",
    "Done": "#0f766e",
    "At Risk": "#dc2626",
    "Open": "#2563eb",
}


@dataclass
class DataBundle:
    trials: pd.DataFrame
    sites: pd.DataFrame
    participants: pd.DataFrame
    adverse_events: pd.DataFrame
    milestones: pd.DataFrame
    daily_metrics: pd.DataFrame
    source: str
    error: str | None = None


def normalize_database_url(url: str) -> str:
    if url.startswith("postgresql+"):
        return url
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+psycopg://", 1)
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql+psycopg://", 1)
    return url


def get_database_url() -> str:
    for key in ("DATABASE_URL", "POSTGRES_URL"):
        value = os.getenv(key)
        if value:
            return normalize_database_url(value)

    try:
        if "database_url" in st.secrets:
            return normalize_database_url(str(st.secrets["database_url"]))
        if "database" in st.secrets and "url" in st.secrets["database"]:
            return normalize_database_url(str(st.secrets["database"]["url"]))
    except Exception:
        pass

    return DEFAULT_DATABASE_URL


@st.cache_resource(show_spinner=False)
def get_engine(database_url: str) -> Engine:
    return create_engine(database_url, pool_pre_ping=True)


@st.cache_data(ttl=60, show_spinner="Loading clinical trial analytics data...")
def load_data(database_url: str) -> DataBundle:
    try:
        engine = get_engine(database_url)
        initialize_postgres(engine)
        return read_postgres_data(engine)
    except Exception as exc:
        return generate_trial_data(
            source="Demo data",
            error=f"{type(exc).__name__}: {exc}",
        )


def initialize_postgres(engine: Engine) -> None:
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    statements = [statement.strip() for statement in schema_sql.split(";") if statement.strip()]

    with engine.begin() as conn:
        for statement in statements:
            conn.exec_driver_sql(statement)
        trial_count = conn.execute(text("SELECT COUNT(*) FROM trials")).scalar_one()

    if trial_count == 0:
        seed = generate_trial_data(source="PostgreSQL")
        write_seed_data(engine, seed)


def write_seed_data(engine: Engine, seed: DataBundle) -> None:
    tables = {
        "trials": seed.trials,
        "sites": seed.sites,
        "participants": seed.participants,
        "adverse_events": seed.adverse_events,
        "milestones": seed.milestones,
        "daily_metrics": seed.daily_metrics,
    }
    with engine.begin() as conn:
        for table_name, frame in tables.items():
            frame.to_sql(table_name, conn, if_exists="append", index=False, method="multi")


def read_postgres_data(engine: Engine) -> DataBundle:
    tables: dict[str, pd.DataFrame] = {}
    queries = {
        "trials": "SELECT * FROM trials ORDER BY start_date, trial_id",
        "sites": "SELECT * FROM sites ORDER BY trial_id, site_id",
        "participants": "SELECT * FROM participants ORDER BY screening_date, participant_id",
        "adverse_events": "SELECT * FROM adverse_events ORDER BY event_date DESC, event_id",
        "milestones": "SELECT * FROM milestones ORDER BY target_date, trial_id",
        "daily_metrics": "SELECT * FROM daily_metrics ORDER BY metric_date, trial_id",
    }
    with engine.connect() as conn:
        for name, query in queries.items():
            tables[name] = pd.read_sql_query(text(query), conn)

    return coerce_dates(
        DataBundle(
            trials=tables["trials"],
            sites=tables["sites"],
            participants=tables["participants"],
            adverse_events=tables["adverse_events"],
            milestones=tables["milestones"],
            daily_metrics=tables["daily_metrics"],
            source="PostgreSQL",
        )
    )


def coerce_dates(bundle: DataBundle) -> DataBundle:
    date_columns = {
        "trials": ["start_date", "planned_end_date"],
        "sites": ["activation_date"],
        "participants": ["screening_date", "consent_date", "randomization_date"],
        "adverse_events": ["event_date"],
        "milestones": ["target_date", "completed_date"],
        "daily_metrics": ["metric_date"],
    }
    for frame_name, columns in date_columns.items():
        frame = getattr(bundle, frame_name)
        for column in columns:
            if column in frame.columns:
                frame[column] = pd.to_datetime(frame[column], errors="coerce")
    return bundle


def generate_trial_data(source: str = "Demo data", error: str | None = None) -> DataBundle:
    rng = random.Random(9184)
    np_rng = np.random.default_rng(9184)
    today = pd.Timestamp(datetime.now().date())

    trial_rows = [
        {
            "trial_id": "TR-ONC-301",
            "protocol_id": "ONC-301",
            "title": "Neximab plus standard therapy in HER2+ solid tumors",
            "phase": "Phase III",
            "indication": "Oncology",
            "sponsor": "Helixor Therapeutics",
            "principal_investigator": "Dr. Maya Singh",
            "status": "Recruiting",
            "start_date": today - pd.Timedelta(days=265),
            "planned_end_date": today + pd.Timedelta(days=185),
            "target_enrollment": 320,
            "active_sites": 14,
        },
        {
            "trial_id": "TR-CV-214",
            "protocol_id": "CV-214",
            "title": "Cardiometabolic outcomes after GLP-1 dose optimization",
            "phase": "Phase II",
            "indication": "Cardiology",
            "sponsor": "Northstar Bio",
            "principal_investigator": "Dr. Elena Fischer",
            "status": "Active",
            "start_date": today - pd.Timedelta(days=205),
            "planned_end_date": today + pd.Timedelta(days=120),
            "target_enrollment": 180,
            "active_sites": 8,
        },
        {
            "trial_id": "TR-NEU-118",
            "protocol_id": "NEU-118",
            "title": "Adaptive neuromodulation for treatment-resistant migraine",
            "phase": "Phase II",
            "indication": "Neurology",
            "sponsor": "Cortexa Medical",
            "principal_investigator": "Dr. Daniel Cho",
            "status": "Recruiting",
            "start_date": today - pd.Timedelta(days=154),
            "planned_end_date": today + pd.Timedelta(days=230),
            "target_enrollment": 145,
            "active_sites": 7,
        },
        {
            "trial_id": "TR-INF-407",
            "protocol_id": "INF-407",
            "title": "Post-market safety surveillance for long-acting antiviral therapy",
            "phase": "Phase IV",
            "indication": "Infectious Disease",
            "sponsor": "Valence Pharma",
            "principal_investigator": "Dr. Amina Haddad",
            "status": "Follow-up",
            "start_date": today - pd.Timedelta(days=318),
            "planned_end_date": today + pd.Timedelta(days=64),
            "target_enrollment": 260,
            "active_sites": 10,
        },
        {
            "trial_id": "TR-RD-052",
            "protocol_id": "RD-052",
            "title": "First-in-human enzyme replacement for rare metabolic disorder",
            "phase": "Phase I/II",
            "indication": "Rare Disease",
            "sponsor": "Aurora Genomics",
            "principal_investigator": "Dr. Rafael Ortiz",
            "status": "Startup",
            "start_date": today - pd.Timedelta(days=72),
            "planned_end_date": today + pd.Timedelta(days=300),
            "target_enrollment": 48,
            "active_sites": 5,
        },
    ]
    trials = pd.DataFrame(trial_rows)

    sites = build_sites(trials, rng, np_rng, today)
    participants = build_participants(trials, sites, rng, np_rng, today)
    adverse_events = build_adverse_events(participants, rng, np_rng, today)
    milestones = build_milestones(trials, rng, today)
    daily_metrics = build_daily_metrics(trials, participants, adverse_events, rng, np_rng, today)

    return coerce_dates(
        DataBundle(
            trials=trials,
            sites=sites,
            participants=participants,
            adverse_events=adverse_events,
            milestones=milestones,
            daily_metrics=daily_metrics,
            source=source,
            error=error,
        )
    )


def build_sites(
    trials: pd.DataFrame,
    rng: random.Random,
    np_rng: np.random.Generator,
    today: pd.Timestamp,
) -> pd.DataFrame:
    country_regions = [
        ("United States", "North America"),
        ("Canada", "North America"),
        ("Germany", "Europe"),
        ("Spain", "Europe"),
        ("United Kingdom", "Europe"),
        ("Poland", "Europe"),
        ("Brazil", "Latin America"),
        ("Mexico", "Latin America"),
        ("Japan", "Asia Pacific"),
        ("South Korea", "Asia Pacific"),
        ("Australia", "Asia Pacific"),
    ]
    city_names = [
        "Boston",
        "Chicago",
        "Toronto",
        "Berlin",
        "Madrid",
        "London",
        "Warsaw",
        "Sao Paulo",
        "Monterrey",
        "Tokyo",
        "Seoul",
        "Melbourne",
    ]
    site_prefixes = ["University", "Memorial", "Regional", "Central", "St. Anne", "Metro"]
    rows = []
    site_counter = 100

    for trial in trials.itertuples(index=False):
        weights = np_rng.dirichlet(np.ones(trial.active_sites))
        raw_targets = np.maximum(4, np.round(weights * trial.target_enrollment).astype(int))
        scale = trial.target_enrollment / raw_targets.sum()
        site_targets = np.maximum(3, np.round(raw_targets * scale).astype(int))

        for site_index in range(trial.active_sites):
            site_counter += 1
            country, region = rng.choice(country_regions)
            city = rng.choice(city_names)
            activation_date = trial.start_date + pd.Timedelta(days=rng.randint(0, 85))
            if activation_date > today:
                site_status = "Pending Activation"
            else:
                site_status = rng.choices(
                    ["Activated", "Paused", "Closeout"],
                    weights=[0.86, 0.08, 0.06],
                )[0]
                if trial.status in ["Startup", "Recruiting"] and site_status == "Closeout":
                    site_status = "Activated"

            rows.append(
                {
                    "site_id": f"SITE-{site_counter}",
                    "trial_id": trial.trial_id,
                    "site_name": f"{rng.choice(site_prefixes)} {city} Research Center",
                    "country": country,
                    "region": region,
                    "activation_date": activation_date,
                    "status": site_status,
                    "target_enrollment": int(site_targets[site_index]),
                }
            )

    return pd.DataFrame(rows)


def build_participants(
    trials: pd.DataFrame,
    sites: pd.DataFrame,
    rng: random.Random,
    np_rng: np.random.Generator,
    today: pd.Timestamp,
) -> pd.DataFrame:
    trial_completion = {
        "Startup": 0.12,
        "Recruiting": 0.48,
        "Active": 0.73,
        "Follow-up": 0.91,
        "Closeout": 0.98,
    }
    cohorts = ["Dose A", "Dose B", "Control", "Expansion", "Sentinel"]
    age_groups = ["18-34", "35-49", "50-64", "65+"]
    rows = []
    participant_counter = 40000

    for trial in trials.itertuples(index=False):
        trial_sites = sites[sites["trial_id"] == trial.trial_id].copy()
        site_weights = trial_sites["target_enrollment"].to_numpy(dtype=float)
        site_weights = site_weights / site_weights.sum()
        randomized_goal = max(2, int(trial.target_enrollment * trial_completion[trial.status]))
        screen_fail_rate = 0.14 if trial.phase in ["Phase I", "Phase I/II"] else 0.19
        screened_goal = int(randomized_goal * (1.15 + screen_fail_rate))
        enrollment_window = max(10, int((min(today, trial.planned_end_date) - trial.start_date).days))

        for _ in range(screened_goal):
            participant_counter += 1
            site_row = trial_sites.iloc[int(np_rng.choice(len(trial_sites), p=site_weights))]
            screening_date = trial.start_date + pd.Timedelta(days=rng.randint(0, enrollment_window))
            screening_date = min(screening_date, today)
            consent_date = screening_date + pd.Timedelta(days=rng.randint(0, 3))
            consent_date = min(consent_date, today)
            randomization_date: pd.Timestamp | pd.NaT = pd.NaT

            if rng.random() < screen_fail_rate:
                status = "Screen Failed"
            elif (today - consent_date).days <= rng.randint(2, 10) and rng.random() < 0.35:
                status = "Screening"
            else:
                candidate_randomization = consent_date + pd.Timedelta(days=rng.randint(1, 14))
                if candidate_randomization > today:
                    status = "Consented"
                else:
                    randomization_date = candidate_randomization
                    days_on_study = (today - randomization_date).days
                    if days_on_study > 135 and rng.random() < 0.24:
                        status = "Completed"
                    elif days_on_study > 21 and rng.random() < 0.07:
                        status = "Withdrawn"
                    else:
                        status = "Enrolled"

            risk_score = round(float(np.clip(np_rng.beta(2.2, 4.8), 0.03, 0.96)), 2)
            visit_compliance = round(float(np.clip(np_rng.normal(0.88 - risk_score * 0.18, 0.08), 0.45, 1.0)), 2)
            rows.append(
                {
                    "participant_id": f"PT-{participant_counter}",
                    "trial_id": trial.trial_id,
                    "site_id": site_row["site_id"],
                    "screening_date": screening_date,
                    "consent_date": consent_date if status != "Screen Failed" else pd.NaT,
                    "randomization_date": randomization_date,
                    "status": status,
                    "cohort": rng.choice(cohorts),
                    "age_group": rng.choices(age_groups, weights=[0.14, 0.28, 0.34, 0.24])[0],
                    "sex": rng.choice(["Female", "Male"]),
                    "risk_score": risk_score,
                    "visit_compliance": visit_compliance,
                }
            )

    return pd.DataFrame(rows)


def build_adverse_events(
    participants: pd.DataFrame,
    rng: random.Random,
    np_rng: np.random.Generator,
    today: pd.Timestamp,
) -> pd.DataFrame:
    terms = [
        "Headache",
        "Nausea",
        "Injection site reaction",
        "Fatigue",
        "Elevated liver enzymes",
        "Dizziness",
        "Hypertension",
        "Neutropenia",
        "Pyrexia",
        "Arrhythmia",
    ]
    outcomes = ["Recovered", "Recovering", "Ongoing", "Resolved with sequelae"]
    actions = [
        "Dose unchanged",
        "Dose interrupted",
        "Concomitant medication",
        "Observation",
        "Study treatment withdrawn",
        "Hospitalization",
    ]
    rows = []
    ae_counter = 70000
    randomized = participants[participants["randomization_date"].notna()].copy()

    for participant in randomized.itertuples(index=False):
        days_on_study = max(1, int((today - participant.randomization_date).days))
        event_lambda = 0.14 + participant.risk_score * 0.38 + min(days_on_study, 180) / 900
        event_count = int(min(4, np_rng.poisson(event_lambda)))

        for _ in range(event_count):
            ae_counter += 1
            event_date = participant.randomization_date + pd.Timedelta(days=rng.randint(1, days_on_study))
            severity = rng.choices(SEVERITY_ORDER, weights=[0.53, 0.31, 0.13, 0.03])[0]
            serious = severity == "Life-threatening" or (
                severity == "Severe" and rng.random() < 0.62
            ) or (severity == "Moderate" and rng.random() < 0.06)
            relatedness = rng.choices(
                ["Unrelated", "Unlikely", "Possible", "Probable", "Definite"],
                weights=[0.28, 0.22, 0.32, 0.14, 0.04],
            )[0]
            rows.append(
                {
                    "event_id": f"AE-{ae_counter}",
                    "trial_id": participant.trial_id,
                    "site_id": participant.site_id,
                    "participant_id": participant.participant_id,
                    "event_date": event_date,
                    "ae_term": rng.choice(terms),
                    "severity": severity,
                    "serious": bool(serious),
                    "relatedness": relatedness,
                    "outcome": rng.choices(outcomes, weights=[0.45, 0.29, 0.22, 0.04])[0],
                    "action_taken": rng.choice(actions),
                }
            )

    return pd.DataFrame(rows)


def build_milestones(
    trials: pd.DataFrame,
    rng: random.Random,
    today: pd.Timestamp,
) -> pd.DataFrame:
    rows = []
    milestone_counter = 500

    for trial in trials.itertuples(index=False):
        duration_days = max(180, int((trial.planned_end_date - trial.start_date).days))
        definitions = [
            ("Protocol approved", trial.start_date - pd.Timedelta(days=45)),
            ("First site activated", trial.start_date + pd.Timedelta(days=14)),
            ("First patient in", trial.start_date + pd.Timedelta(days=35)),
            ("50% enrollment", trial.start_date + pd.Timedelta(days=int(duration_days * 0.42))),
            ("Last patient in", trial.planned_end_date - pd.Timedelta(days=70)),
            ("Database lock", trial.planned_end_date + pd.Timedelta(days=30)),
        ]

        for milestone_name, target_date in definitions:
            milestone_counter += 1
            completed_date = pd.NaT
            if target_date <= today and rng.random() < 0.84:
                completed_date = target_date + pd.Timedelta(days=rng.randint(-5, 17))
                status = "Done"
            elif target_date < today or target_date <= today + pd.Timedelta(days=30):
                status = "At Risk"
            else:
                status = "Open"

            rows.append(
                {
                    "milestone_id": f"MS-{milestone_counter}",
                    "trial_id": trial.trial_id,
                    "milestone_name": milestone_name,
                    "target_date": target_date,
                    "completed_date": completed_date,
                    "status": status,
                }
            )

    return pd.DataFrame(rows)


def build_daily_metrics(
    trials: pd.DataFrame,
    participants: pd.DataFrame,
    adverse_events: pd.DataFrame,
    rng: random.Random,
    np_rng: np.random.Generator,
    today: pd.Timestamp,
) -> pd.DataFrame:
    rows = []

    for trial in trials.itertuples(index=False):
        trial_participants = participants[participants["trial_id"] == trial.trial_id].copy()
        trial_events = adverse_events[adverse_events["trial_id"] == trial.trial_id].copy()
        metric_start = max(trial.start_date, today - pd.Timedelta(days=365))
        date_index = pd.date_range(metric_start, today, freq="D")

        screened_by_day = count_dates(trial_participants, "screening_date")
        consented_by_day = count_dates(trial_participants, "consent_date")
        randomized_by_day = count_dates(trial_participants, "randomization_date")
        ae_by_day = count_dates(trial_events, "event_date")
        backlog = rng.randint(18, 46)
        cumulative_randomized = 0

        for metric_date in date_index:
            day_key = metric_date.normalize()
            screened = int(screened_by_day.get(day_key, 0))
            enrolled = int(consented_by_day.get(day_key, 0))
            randomized = int(randomized_by_day.get(day_key, 0))
            ae_count = int(ae_by_day.get(day_key, 0))
            cumulative_randomized += randomized
            new_queries = int(np_rng.poisson(1.4 + screened * 0.45 + ae_count * 1.2))
            closed_queries = int(np_rng.poisson(1.8 + backlog * 0.035))
            backlog = max(0, backlog + new_queries - closed_queries)
            visits = int(np_rng.poisson(max(0.4, cumulative_randomized * 0.035)))
            deviations = int(np_rng.poisson(0.15 + randomized * 0.12 + ae_count * 0.08))
            lag = round(float(np.clip(np_rng.normal(2.4 + backlog / 80, 0.75), 0.4, 9.5)), 1)
            rows.append(
                {
                    "metric_date": metric_date,
                    "trial_id": trial.trial_id,
                    "screened": screened,
                    "enrolled": enrolled,
                    "randomized": randomized,
                    "completed_visits": visits,
                    "protocol_deviations": deviations,
                    "query_backlog": backlog,
                    "data_entry_lag_days": lag,
                }
            )

    return pd.DataFrame(rows)


def count_dates(frame: pd.DataFrame, column: str) -> dict[pd.Timestamp, int]:
    if frame.empty or column not in frame.columns:
        return {}
    dates = pd.to_datetime(frame[column], errors="coerce").dropna().dt.normalize()
    return dates.value_counts().to_dict()


def filter_bundle(
    data: DataBundle,
    trial_ids: list[str],
    selected_severities: list[str],
    date_window: tuple[date, date],
) -> DataBundle:
    start_ts = pd.Timestamp(date_window[0])
    end_ts = pd.Timestamp(date_window[1])
    trials = data.trials[data.trials["trial_id"].isin(trial_ids)].copy()
    sites = data.sites[data.sites["trial_id"].isin(trial_ids)].copy()
    participants = data.participants[data.participants["trial_id"].isin(trial_ids)].copy()
    milestones = data.milestones[data.milestones["trial_id"].isin(trial_ids)].copy()
    daily_metrics = data.daily_metrics[
        (data.daily_metrics["trial_id"].isin(trial_ids))
        & (data.daily_metrics["metric_date"] >= start_ts)
        & (data.daily_metrics["metric_date"] <= end_ts)
    ].copy()
    adverse_events = data.adverse_events[
        (data.adverse_events["trial_id"].isin(trial_ids))
        & (data.adverse_events["severity"].isin(selected_severities))
        & (data.adverse_events["event_date"] >= start_ts)
        & (data.adverse_events["event_date"] <= end_ts)
    ].copy()
    return DataBundle(
        trials=trials,
        sites=sites,
        participants=participants,
        adverse_events=adverse_events,
        milestones=milestones,
        daily_metrics=daily_metrics,
        source=data.source,
        error=data.error,
    )


def latest_metric_by_trial(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        return metrics
    return metrics.sort_values("metric_date").groupby("trial_id", as_index=False).tail(1)


def get_trial_rollup(data: DataBundle) -> pd.DataFrame:
    if data.trials.empty:
        return pd.DataFrame()
    randomized = (
        data.participants[data.participants["randomization_date"].notna()]
        .groupby("trial_id", as_index=False)
        .size()
        .rename(columns={"size": "randomized"})
    )
    screened = (
        data.participants.groupby("trial_id", as_index=False)
        .size()
        .rename(columns={"size": "screened"})
    )
    serious = (
        data.adverse_events[data.adverse_events["serious"] == True]
        .groupby("trial_id", as_index=False)
        .size()
        .rename(columns={"size": "serious_aes"})
    )
    site_counts = (
        data.sites.groupby("trial_id", as_index=False)
        .size()
        .rename(columns={"size": "site_count"})
    )
    rollup = (
        data.trials.merge(randomized, on="trial_id", how="left")
        .merge(screened, on="trial_id", how="left")
        .merge(serious, on="trial_id", how="left")
        .merge(site_counts, on="trial_id", how="left")
    )
    for column in ["randomized", "screened", "serious_aes", "site_count"]:
        rollup[column] = rollup[column].fillna(0).astype(int)
    rollup["enrollment_rate"] = rollup["randomized"] / rollup["target_enrollment"].replace(0, np.nan)
    rollup["enrollment_rate"] = rollup["enrollment_rate"].fillna(0)
    rollup["label"] = rollup["protocol_id"] + " | " + rollup["indication"]
    next_milestones = next_milestone_by_trial(data.milestones)
    return rollup.merge(next_milestones, on="trial_id", how="left")


def next_milestone_by_trial(milestones: pd.DataFrame) -> pd.DataFrame:
    if milestones.empty:
        return pd.DataFrame(columns=["trial_id", "next_milestone"])
    open_items = milestones[milestones["status"] != "Done"].copy()
    if open_items.empty:
        done = milestones.sort_values("target_date").groupby("trial_id", as_index=False).tail(1)
        done["next_milestone"] = "All planned milestones complete"
        return done[["trial_id", "next_milestone"]]
    next_items = open_items.sort_values("target_date").groupby("trial_id", as_index=False).head(1)
    next_items["next_milestone"] = next_items["milestone_name"] + " (" + next_items["status"] + ")"
    return next_items[["trial_id", "next_milestone"]]


def build_summary(data: DataBundle, date_window: tuple[date, date]) -> dict[str, float | int]:
    target = int(data.trials["target_enrollment"].sum()) if not data.trials.empty else 0
    randomized = int(data.participants["randomization_date"].notna().sum()) if not data.participants.empty else 0
    completed = int((data.participants["status"] == "Completed").sum()) if not data.participants.empty else 0
    screened = int(len(data.participants))
    screen_failed = int((data.participants["status"] == "Screen Failed").sum()) if not data.participants.empty else 0
    enrollment_window = data.daily_metrics["randomized"].sum() if not data.daily_metrics.empty else 0
    days = max(1, (date_window[1] - date_window[0]).days + 1)
    latest = latest_metric_by_trial(data.daily_metrics)
    query_backlog = int(latest["query_backlog"].sum()) if not latest.empty else 0
    avg_lag = float(latest["data_entry_lag_days"].mean()) if not latest.empty else 0.0
    serious_events = int(data.adverse_events["serious"].sum()) if not data.adverse_events.empty else 0
    protocol_deviations = int(data.daily_metrics["protocol_deviations"].sum()) if not data.daily_metrics.empty else 0
    activated_sites = int((data.sites["status"] == "Activated").sum()) if not data.sites.empty else 0
    total_sites = int(len(data.sites))

    return {
        "target": target,
        "randomized": randomized,
        "completed": completed,
        "screened": screened,
        "enrollment_rate": randomized / target if target else 0,
        "new_randomized_per_week": enrollment_window / days * 7,
        "screen_fail_rate": screen_failed / screened if screened else 0,
        "serious_ae_rate": serious_events / randomized * 100 if randomized else 0,
        "query_backlog": query_backlog,
        "avg_lag": avg_lag,
        "protocol_deviations": protocol_deviations,
        "activated_sites": activated_sites,
        "total_sites": total_sites,
    }


def blank_figure(title: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        title=title,
        height=320,
        margin=dict(l=12, r=12, t=48, b=18),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        annotations=[
            dict(
                text="No data for the current filters",
                showarrow=False,
                x=0.5,
                y=0.5,
                xref="paper",
                yref="paper",
                font=dict(color="#64748b"),
            )
        ],
    )
    return fig


def render_metric_grid(summary: dict[str, float | int]) -> None:
    row_one = st.columns(4)
    row_two = st.columns(4)
    row_one[0].metric("Target Attainment", f"{summary['enrollment_rate']:.0%}", f"{summary['randomized']} / {summary['target']}")
    row_one[1].metric("Weekly Enrollment", f"{summary['new_randomized_per_week']:.1f}", "randomized pace")
    row_one[2].metric("Serious AE Rate", f"{summary['serious_ae_rate']:.1f}", "per 100 randomized")
    row_one[3].metric("Query Backlog", f"{summary['query_backlog']}", "open data queries")
    row_two[0].metric("Screen Fail Rate", f"{summary['screen_fail_rate']:.0%}", f"{summary['screened']} screened")
    row_two[1].metric("Data Entry Lag", f"{summary['avg_lag']:.1f} days", "latest average")
    row_two[2].metric("Activated Sites", f"{summary['activated_sites']}", f"of {summary['total_sites']}")
    row_two[3].metric("Protocol Deviations", f"{summary['protocol_deviations']}", "selected window")


def make_trial_progress_chart(rollup: pd.DataFrame) -> go.Figure:
    if rollup.empty:
        return blank_figure("Enrollment Progress by Trial")
    chart_df = rollup.sort_values("enrollment_rate", ascending=True)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=chart_df["label"],
            x=chart_df["target_enrollment"],
            orientation="h",
            name="Target",
            marker_color="#d8dee8",
            hovertemplate="%{y}<br>Target: %{x}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=chart_df["label"],
            x=chart_df["randomized"],
            orientation="h",
            name="Randomized",
            marker_color="#0f766e",
            text=(chart_df["enrollment_rate"] * 100).round(0).astype(int).astype(str) + "%",
            textposition="outside",
            hovertemplate="%{y}<br>Randomized: %{x}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Enrollment Progress by Trial",
        barmode="overlay",
        height=360,
        xaxis_title="Participants",
        yaxis_title=None,
        legend_title=None,
        margin=dict(l=12, r=42, t=50, b=20),
    )
    return fig


def make_trial_timeline(trials: pd.DataFrame) -> go.Figure:
    if trials.empty:
        return blank_figure("Clinical Trial Timeline")
    plot_df = trials.copy()
    plot_df["trial_label"] = plot_df["protocol_id"] + " | " + plot_df["phase"]
    fig = px.timeline(
        plot_df,
        x_start="start_date",
        x_end="planned_end_date",
        y="trial_label",
        color="status",
        color_discrete_map=STATUS_COLORS,
        hover_data=["title", "indication", "target_enrollment", "principal_investigator"],
    )
    fig.add_vline(x=datetime.now(), line_dash="dot", line_color="#111827")
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_layout(
        title="Clinical Trial Timeline",
        height=360,
        xaxis_title=None,
        legend_title=None,
        margin=dict(l=12, r=12, t=50, b=20),
    )
    return fig


def make_milestone_chart(milestones: pd.DataFrame, trials: pd.DataFrame) -> go.Figure:
    if milestones.empty:
        return blank_figure("Milestone Risk")
    plot_df = milestones.merge(trials[["trial_id", "protocol_id"]], on="trial_id", how="left")
    plot_df["label"] = plot_df["protocol_id"] + " | " + plot_df["milestone_name"]
    fig = px.scatter(
        plot_df,
        x="target_date",
        y="label",
        color="status",
        symbol="status",
        color_discrete_map=STATUS_COLORS,
        hover_data=["completed_date"],
    )
    fig.add_vline(x=datetime.now(), line_dash="dot", line_color="#111827")
    fig.update_layout(
        title="Milestone Risk",
        height=390,
        xaxis_title=None,
        yaxis_title=None,
        legend_title=None,
        margin=dict(l=12, r=12, t=50, b=20),
    )
    return fig


def make_enrollment_trend(
    participants: pd.DataFrame,
    trials: pd.DataFrame,
    date_window: tuple[date, date],
) -> go.Figure:
    if participants.empty or trials.empty:
        return blank_figure("Cumulative Enrollment")
    start_ts = pd.Timestamp(date_window[0])
    end_ts = pd.Timestamp(date_window[1])
    days = pd.date_range(start_ts, end_ts, freq="D")
    rows = []
    randomized = participants[participants["randomization_date"].notna()].copy()

    for trial in trials.itertuples(index=False):
        dates = pd.to_datetime(
            randomized[randomized["trial_id"] == trial.trial_id]["randomization_date"],
            errors="coerce",
        ).dropna().dt.normalize()
        baseline = int((dates < start_ts).sum())
        daily_counts = dates[(dates >= start_ts) & (dates <= end_ts)].value_counts().to_dict()
        running_total = baseline
        for day in days:
            running_total += int(daily_counts.get(day.normalize(), 0))
            rows.append(
                {
                    "date": day,
                    "randomized": running_total,
                    "protocol_id": trial.protocol_id,
                    "target": trial.target_enrollment,
                }
            )

    trend = pd.DataFrame(rows)
    fig = px.line(
        trend,
        x="date",
        y="randomized",
        color="protocol_id",
        markers=False,
        hover_data=["target"],
    )
    fig.update_layout(
        title="Cumulative Enrollment",
        height=390,
        yaxis_title="Randomized participants",
        xaxis_title=None,
        legend_title=None,
        margin=dict(l=12, r=12, t=50, b=20),
    )
    return fig


def make_site_enrollment_chart(data: DataBundle) -> go.Figure:
    if data.sites.empty:
        return blank_figure("Top Enrolling Sites")
    randomized = data.participants[data.participants["randomization_date"].notna()]
    counts = randomized.groupby("site_id", as_index=False).size().rename(columns={"size": "randomized"})
    site_rollup = data.sites.merge(counts, on="site_id", how="left")
    site_rollup["randomized"] = site_rollup["randomized"].fillna(0).astype(int)
    site_rollup = site_rollup.sort_values("randomized", ascending=False).head(12)
    site_rollup["label"] = site_rollup["site_name"] + " | " + site_rollup["country"]
    fig = px.bar(
        site_rollup.sort_values("randomized"),
        x="randomized",
        y="label",
        orientation="h",
        color="status",
        color_discrete_map={
            "Activated": "#0f766e",
            "Paused": "#d97706",
            "Closeout": "#7c3aed",
            "Pending Activation": "#64748b",
        },
        text="randomized",
    )
    fig.update_layout(
        title="Top Enrolling Sites",
        height=390,
        xaxis_title="Randomized participants",
        yaxis_title=None,
        legend_title=None,
        margin=dict(l=12, r=12, t=50, b=20),
    )
    return fig


def make_enrollment_funnel(participants: pd.DataFrame) -> go.Figure:
    if participants.empty:
        return blank_figure("Enrollment Funnel")
    values = [
        len(participants),
        int(participants["consent_date"].notna().sum()),
        int(participants["randomization_date"].notna().sum()),
        int((participants["status"] == "Completed").sum()),
    ]
    fig = go.Figure(
        go.Funnel(
            y=["Screened", "Consented", "Randomized", "Completed"],
            x=values,
            marker=dict(color=["#2563eb", "#0f766e", "#7c3aed", "#d97706"]),
            textinfo="value+percent previous",
        )
    )
    fig.update_layout(
        title="Enrollment Funnel",
        height=330,
        margin=dict(l=12, r=12, t=50, b=20),
    )
    return fig


def make_demographics_chart(participants: pd.DataFrame) -> go.Figure:
    if participants.empty:
        return blank_figure("Participant Mix")
    enrolled = participants[participants["randomization_date"].notna()].copy()
    counts = enrolled.groupby(["age_group", "sex"], as_index=False).size()
    fig = px.bar(
        counts,
        x="age_group",
        y="size",
        color="sex",
        barmode="group",
        category_orders={"age_group": ["18-34", "35-49", "50-64", "65+"]},
        color_discrete_map={"Female": "#2563eb", "Male": "#0f766e"},
        text_auto=True,
    )
    fig.update_layout(
        title="Participant Mix",
        height=330,
        xaxis_title="Age group",
        yaxis_title="Participants",
        legend_title=None,
        margin=dict(l=12, r=12, t=50, b=20),
    )
    return fig


def make_ae_severity_chart(adverse_events: pd.DataFrame) -> go.Figure:
    if adverse_events.empty:
        return blank_figure("Adverse Events by Severity")
    plot_df = adverse_events.copy()
    plot_df["serious_label"] = np.where(plot_df["serious"], "Serious", "Non-serious")
    counts = plot_df.groupby(["severity", "serious_label"], as_index=False).size()
    fig = px.bar(
        counts,
        x="severity",
        y="size",
        color="serious_label",
        category_orders={"severity": SEVERITY_ORDER},
        color_discrete_map={"Serious": "#dc2626", "Non-serious": "#2563eb"},
        text_auto=True,
    )
    fig.update_layout(
        title="Adverse Events by Severity",
        height=340,
        xaxis_title=None,
        yaxis_title="Events",
        legend_title=None,
        margin=dict(l=12, r=12, t=50, b=20),
    )
    return fig


def make_ae_timeline(adverse_events: pd.DataFrame) -> go.Figure:
    if adverse_events.empty:
        return blank_figure("Adverse Event Trend")
    plot_df = adverse_events.copy()
    plot_df["week"] = plot_df["event_date"].dt.to_period("W").apply(lambda period: period.start_time)
    counts = plot_df.groupby(["week", "severity"], as_index=False).size()
    fig = px.bar(
        counts,
        x="week",
        y="size",
        color="severity",
        category_orders={"severity": SEVERITY_ORDER},
        color_discrete_map=SEVERITY_COLORS,
    )
    fig.update_layout(
        title="Adverse Event Trend",
        height=340,
        xaxis_title=None,
        yaxis_title="Events",
        legend_title=None,
        margin=dict(l=12, r=12, t=50, b=20),
    )
    return fig


def make_safety_rate_chart(data: DataBundle, rollup: pd.DataFrame) -> go.Figure:
    if rollup.empty:
        return blank_figure("Safety Event Rates")
    all_events = data.adverse_events.groupby("trial_id", as_index=False).size().rename(columns={"size": "all_aes"})
    serious_events = (
        data.adverse_events[data.adverse_events["serious"] == True]
        .groupby("trial_id", as_index=False)
        .size()
        .rename(columns={"size": "serious_aes_window"})
    )
    rates = (
        rollup[["trial_id", "protocol_id", "randomized"]]
        .merge(all_events, on="trial_id", how="left")
        .merge(serious_events, on="trial_id", how="left")
    )
    rates[["all_aes", "serious_aes_window"]] = rates[["all_aes", "serious_aes_window"]].fillna(0)
    rates["All AEs"] = rates["all_aes"] / rates["randomized"].replace(0, np.nan) * 100
    rates["Serious AEs"] = rates["serious_aes_window"] / rates["randomized"].replace(0, np.nan) * 100
    chart_df = rates.melt(
        id_vars=["protocol_id"],
        value_vars=["All AEs", "Serious AEs"],
        var_name="event_type",
        value_name="rate",
    ).fillna(0)
    fig = px.bar(
        chart_df,
        x="protocol_id",
        y="rate",
        color="event_type",
        barmode="group",
        color_discrete_map={"All AEs": "#2563eb", "Serious AEs": "#dc2626"},
        text_auto=".1f",
    )
    fig.update_layout(
        title="Safety Event Rates per 100 Randomized",
        height=340,
        xaxis_title=None,
        yaxis_title="Rate",
        legend_title=None,
        margin=dict(l=12, r=12, t=50, b=20),
    )
    return fig


def make_kpi_line_chart(metrics: pd.DataFrame, trials: pd.DataFrame, metric_col: str, title: str) -> go.Figure:
    if metrics.empty:
        return blank_figure(title)
    plot_df = metrics.merge(trials[["trial_id", "protocol_id"]], on="trial_id", how="left")
    fig = px.line(plot_df, x="metric_date", y=metric_col, color="protocol_id")
    fig.update_layout(
        title=title,
        height=390,
        xaxis_title=None,
        yaxis_title=None,
        legend_title=None,
        margin=dict(l=12, r=12, t=50, b=20),
    )
    return fig


def make_latest_backlog_chart(metrics: pd.DataFrame, trials: pd.DataFrame) -> go.Figure:
    latest = latest_metric_by_trial(metrics)
    if latest.empty:
        return blank_figure("Latest Query Backlog")
    latest = latest.merge(trials[["trial_id", "protocol_id"]], on="trial_id", how="left")
    fig = px.bar(
        latest.sort_values("query_backlog"),
        x="query_backlog",
        y="protocol_id",
        orientation="h",
        color="data_entry_lag_days",
        color_continuous_scale=["#0f766e", "#d97706", "#dc2626"],
        text="query_backlog",
    )
    fig.update_layout(
        title="Latest Query Backlog",
        height=330,
        xaxis_title="Open queries",
        yaxis_title=None,
        margin=dict(l=12, r=12, t=50, b=20),
    )
    return fig


def make_protocol_deviation_heatmap(metrics: pd.DataFrame, trials: pd.DataFrame) -> go.Figure:
    if metrics.empty:
        return blank_figure("Weekly Protocol Deviations")
    plot_df = metrics.merge(trials[["trial_id", "protocol_id"]], on="trial_id", how="left")
    plot_df["week"] = plot_df["metric_date"].dt.to_period("W").apply(lambda period: period.start_time)
    heatmap = plot_df.groupby(["protocol_id", "week"], as_index=False)["protocol_deviations"].sum()
    pivot = heatmap.pivot(index="protocol_id", columns="week", values="protocol_deviations").fillna(0)
    fig = px.imshow(
        pivot,
        aspect="auto",
        color_continuous_scale=["#eef2ff", "#2563eb", "#7f1d1d"],
        text_auto=True,
    )
    fig.update_layout(
        title="Weekly Protocol Deviations",
        height=330,
        xaxis_title=None,
        yaxis_title=None,
        margin=dict(l=12, r=12, t=50, b=20),
    )
    return fig


def make_portfolio_trend(metrics: pd.DataFrame) -> go.Figure:
    if metrics.empty:
        return blank_figure("Portfolio Screening and Enrollment Trend")
    daily = metrics.groupby("metric_date", as_index=False)[["screened", "enrolled", "randomized"]].sum()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily["metric_date"], y=daily["screened"], name="Screened", line=dict(color="#2563eb")))
    fig.add_trace(go.Scatter(x=daily["metric_date"], y=daily["enrolled"], name="Consented", line=dict(color="#0f766e")))
    fig.add_trace(go.Scatter(x=daily["metric_date"], y=daily["randomized"], name="Randomized", line=dict(color="#7c3aed")))
    fig.update_layout(
        title="Portfolio Screening and Enrollment Trend",
        height=360,
        xaxis_title=None,
        yaxis_title="Daily count",
        legend_title=None,
        margin=dict(l=12, r=12, t=50, b=20),
    )
    return fig


def make_enrollment_safety_overlay(
    participants: pd.DataFrame,
    adverse_events: pd.DataFrame,
    date_window: tuple[date, date],
) -> go.Figure:
    if participants.empty:
        return blank_figure("Enrollment and AE Overlay")
    start_ts = pd.Timestamp(date_window[0])
    end_ts = pd.Timestamp(date_window[1])
    weeks = pd.date_range(start_ts, end_ts, freq="W-MON")
    if len(weeks) == 0:
        weeks = pd.date_range(start_ts, end_ts + pd.Timedelta(days=7), freq="W-MON")

    randomized = participants[participants["randomization_date"].notna()].copy()
    randomized["week"] = randomized["randomization_date"].dt.to_period("W").apply(lambda period: period.start_time)
    enrollment = randomized.groupby("week", as_index=False).size().rename(columns={"size": "randomized"})

    if adverse_events.empty:
        events = pd.DataFrame({"week": weeks, "events": 0})
    else:
        event_frame = adverse_events.copy()
        event_frame["week"] = event_frame["event_date"].dt.to_period("W").apply(lambda period: period.start_time)
        events = event_frame.groupby("week", as_index=False).size().rename(columns={"size": "events"})

    timeline = pd.DataFrame({"week": weeks})
    timeline = timeline.merge(enrollment, on="week", how="left").merge(events, on="week", how="left").fillna(0)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=timeline["week"], y=timeline["randomized"], name="Randomized", marker_color="#0f766e"))
    fig.add_trace(
        go.Scatter(
            x=timeline["week"],
            y=timeline["events"],
            name="Adverse events",
            yaxis="y2",
            line=dict(color="#dc2626", width=3),
        )
    )
    fig.update_layout(
        title="Enrollment and AE Overlay",
        height=360,
        xaxis_title=None,
        yaxis=dict(title="Randomized"),
        yaxis2=dict(title="Adverse events", overlaying="y", side="right", showgrid=False),
        legend_title=None,
        margin=dict(l=12, r=12, t=50, b=20),
    )
    return fig


def make_data_quality_trend(metrics: pd.DataFrame) -> go.Figure:
    if metrics.empty:
        return blank_figure("Data Quality Trend")
    daily = metrics.groupby("metric_date", as_index=False).agg(
        query_backlog=("query_backlog", "sum"),
        data_entry_lag_days=("data_entry_lag_days", "mean"),
    )
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily["metric_date"], y=daily["query_backlog"], name="Query backlog", line=dict(color="#2563eb")))
    fig.add_trace(
        go.Scatter(
            x=daily["metric_date"],
            y=daily["data_entry_lag_days"],
            name="Data entry lag",
            yaxis="y2",
            line=dict(color="#d97706", width=3),
        )
    )
    fig.update_layout(
        title="Data Quality Trend",
        height=360,
        xaxis_title=None,
        yaxis=dict(title="Open queries"),
        yaxis2=dict(title="Lag days", overlaying="y", side="right", showgrid=False),
        legend_title=None,
        margin=dict(l=12, r=12, t=50, b=20),
    )
    return fig


def format_trial_table(rollup: pd.DataFrame) -> pd.DataFrame:
    if rollup.empty:
        return pd.DataFrame()
    display = rollup[
        [
            "protocol_id",
            "phase",
            "indication",
            "status",
            "randomized",
            "target_enrollment",
            "enrollment_rate",
            "site_count",
            "serious_aes",
            "next_milestone",
        ]
    ].copy()
    display["enrollment_rate"] = (display["enrollment_rate"] * 100).round(1)
    display.columns = [
        "Protocol",
        "Phase",
        "Indication",
        "Status",
        "Randomized",
        "Target",
        "Enrollment %",
        "Sites",
        "Serious AEs",
        "Next Milestone",
    ]
    return display


def format_ae_table(events: pd.DataFrame, participants: pd.DataFrame, sites: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame(columns=["Date", "Trial", "Site", "Participant", "Term", "Severity", "Serious", "Relatedness", "Outcome"])
    table = events.merge(
        sites[["site_id", "site_name", "country"]],
        on="site_id",
        how="left",
    ).merge(
        participants[["participant_id", "cohort", "age_group"]],
        on="participant_id",
        how="left",
    )
    table = table.sort_values(["serious", "event_date"], ascending=[False, False]).head(80)
    display = table[
        [
            "event_date",
            "trial_id",
            "site_name",
            "participant_id",
            "ae_term",
            "severity",
            "serious",
            "relatedness",
            "outcome",
        ]
    ].copy()
    display["event_date"] = display["event_date"].dt.strftime("%Y-%m-%d")
    display["serious"] = display["serious"].map({True: "Yes", False: "No"})
    display.columns = ["Date", "Trial", "Site", "Participant", "Term", "Severity", "Serious", "Relatedness", "Outcome"]
    return display


def format_site_table(data: DataBundle) -> pd.DataFrame:
    if data.sites.empty:
        return pd.DataFrame()
    randomized = data.participants[data.participants["randomization_date"].notna()]
    counts = randomized.groupby("site_id", as_index=False).size().rename(columns={"size": "Randomized"})
    display = data.sites.merge(counts, on="site_id", how="left")
    display["Randomized"] = display["Randomized"].fillna(0).astype(int)
    display["Enrollment %"] = (display["Randomized"] / display["target_enrollment"].replace(0, np.nan) * 100).fillna(0).round(1)
    display = display.sort_values(["Randomized", "target_enrollment"], ascending=False)
    display = display[
        [
            "site_name",
            "country",
            "region",
            "status",
            "target_enrollment",
            "Randomized",
            "Enrollment %",
        ]
    ].copy()
    display.columns = ["Site", "Country", "Region", "Status", "Target", "Randomized", "Enrollment %"]
    return display


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: #f7fafc;
            color: #111827;
        }
        .block-container {
            max-width: 1620px;
            padding-top: 1rem;
            padding-bottom: 1.75rem;
        }
        section[data-testid="stSidebar"] {
            background: #ffffff;
            border-right: 1px solid #d8dee8;
        }
        [data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #d8dee8;
            border-radius: 8px;
            padding: 0.85rem 0.9rem;
            box-shadow: 0 1px 2px rgba(17, 24, 39, 0.04);
        }
        [data-testid="stMetricLabel"] {
            color: #475569;
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid #d8dee8;
            border-radius: 8px;
            overflow: hidden;
            background: #ffffff;
        }
        h1, h2, h3 {
            letter-spacing: 0;
        }
        .subtitle {
            color: #64748b;
            font-size: 0.95rem;
            margin-bottom: 0.4rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def normalize_date_window(value: object, default_start: date, default_end: date) -> tuple[date, date]:
    if isinstance(value, tuple) and len(value) == 2:
        start, end = value
    elif isinstance(value, list) and len(value) == 2:
        start, end = value
    else:
        start, end = default_start, default_end
    if start > end:
        start, end = end, start
    return start, end


def main() -> None:
    st.set_page_config(
        page_title="Clinical Research Analytics Dashboard",
        page_icon="chart_with_upwards_trend",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()

    database_url = get_database_url()
    data = load_data(database_url)

    st.sidebar.title("Study Controls")
    if data.error:
        st.sidebar.warning("PostgreSQL is not connected. Demo data is loaded.")
        with st.sidebar.expander("Connection detail"):
            st.caption(data.error[:900])
    else:
        st.sidebar.success("Connected to PostgreSQL")

    if st.sidebar.button("Reload data", width="stretch"):
        load_data.clear()
        st.rerun()

    phase_options = [phase for phase in PHASE_ORDER if phase in data.trials["phase"].unique()]
    selected_phases = st.sidebar.multiselect("Phase", options=phase_options, default=phase_options)
    if not selected_phases:
        selected_phases = phase_options

    phase_trials = data.trials[data.trials["phase"].isin(selected_phases)].copy()
    trial_label_map = {
        row.trial_id: f"{row.protocol_id} - {row.indication}"
        for row in phase_trials.itertuples(index=False)
    }
    selected_trials = st.sidebar.multiselect(
        "Trials",
        options=phase_trials["trial_id"].tolist(),
        default=phase_trials["trial_id"].tolist(),
        format_func=lambda trial_id: trial_label_map.get(trial_id, trial_id),
    )
    if not selected_trials:
        selected_trials = phase_trials["trial_id"].tolist()

    selected_severities = st.sidebar.multiselect(
        "AE severity",
        options=SEVERITY_ORDER,
        default=SEVERITY_ORDER,
    )
    if not selected_severities:
        selected_severities = SEVERITY_ORDER

    min_metric_date = data.daily_metrics["metric_date"].min().date()
    max_metric_date = data.daily_metrics["metric_date"].max().date()
    default_start = max(min_metric_date, max_metric_date - timedelta(days=120))
    date_value = st.sidebar.date_input(
        "Analysis window",
        value=(default_start, max_metric_date),
        min_value=min_metric_date,
        max_value=max_metric_date,
    )
    date_window = normalize_date_window(date_value, default_start, max_metric_date)

    filtered = filter_bundle(data, selected_trials, selected_severities, date_window)
    summary = build_summary(filtered, date_window)
    rollup = get_trial_rollup(filtered)

    st.title("Clinical Research Analytics Dashboard")
    st.markdown(
        f"<div class='subtitle'>{len(filtered.trials)} trials | {date_window[0]:%Y-%m-%d} to {date_window[1]:%Y-%m-%d} | Source: {filtered.source}</div>",
        unsafe_allow_html=True,
    )

    render_metric_grid(summary)

    overview_tab, enrollment_tab, safety_tab, kpi_tab, trends_tab = st.tabs(
        ["Portfolio", "Enrollment", "Adverse Events", "KPI Analytics", "Time-Series Trends"]
    )

    with overview_tab:
        left, right = st.columns([1.05, 1])
        with left:
            st.plotly_chart(make_trial_progress_chart(rollup), width="stretch", key="trial_progress")
        with right:
            st.plotly_chart(make_trial_timeline(filtered.trials), width="stretch", key="trial_timeline")

        st.plotly_chart(make_milestone_chart(filtered.milestones, filtered.trials), width="stretch", key="milestone_chart")
        trial_table = format_trial_table(rollup)
        if not trial_table.empty:
            st.dataframe(
                trial_table,
                width="stretch",
                hide_index=True,
                column_config={
                    "Enrollment %": st.column_config.ProgressColumn(
                        "Enrollment %",
                        min_value=0,
                        max_value=100,
                        format="%.1f%%",
                    )
                },
            )

    with enrollment_tab:
        left, right = st.columns([1.35, 0.75])
        with left:
            st.plotly_chart(
                make_enrollment_trend(filtered.participants, filtered.trials, date_window),
                width="stretch",
                key="enrollment_trend",
            )
        with right:
            st.plotly_chart(make_enrollment_funnel(filtered.participants), width="stretch", key="enrollment_funnel")

        left, right = st.columns([1.05, 1])
        with left:
            st.plotly_chart(make_site_enrollment_chart(filtered), width="stretch", key="site_enrollment")
        with right:
            st.plotly_chart(make_demographics_chart(filtered.participants), width="stretch", key="demographics")

        site_table = format_site_table(filtered)
        if not site_table.empty:
            st.dataframe(site_table, width="stretch", hide_index=True, height=390)

    with safety_tab:
        left, right = st.columns([1, 1])
        with left:
            st.plotly_chart(make_ae_severity_chart(filtered.adverse_events), width="stretch", key="ae_severity")
        with right:
            st.plotly_chart(make_safety_rate_chart(filtered, rollup), width="stretch", key="safety_rate")

        st.plotly_chart(make_ae_timeline(filtered.adverse_events), width="stretch", key="ae_timeline")
        st.dataframe(
            format_ae_table(filtered.adverse_events, filtered.participants, filtered.sites),
            width="stretch",
            hide_index=True,
            height=390,
        )

    with kpi_tab:
        metric_options = {
            "Daily randomized": "randomized",
            "Daily screened": "screened",
            "Completed visits": "completed_visits",
            "Protocol deviations": "protocol_deviations",
            "Query backlog": "query_backlog",
            "Data entry lag": "data_entry_lag_days",
        }
        selected_metric_label = st.selectbox("KPI metric", options=list(metric_options.keys()))
        selected_metric = metric_options[selected_metric_label]
        st.plotly_chart(
            make_kpi_line_chart(filtered.daily_metrics, filtered.trials, selected_metric, selected_metric_label),
            width="stretch",
            key="kpi_line",
        )
        left, right = st.columns([1, 1.15])
        with left:
            st.plotly_chart(make_latest_backlog_chart(filtered.daily_metrics, filtered.trials), width="stretch", key="backlog")
        with right:
            st.plotly_chart(
                make_protocol_deviation_heatmap(filtered.daily_metrics, filtered.trials),
                width="stretch",
                key="deviation_heatmap",
            )

    with trends_tab:
        left, right = st.columns([1, 1])
        with left:
            st.plotly_chart(make_portfolio_trend(filtered.daily_metrics), width="stretch", key="portfolio_trend")
        with right:
            st.plotly_chart(
                make_enrollment_safety_overlay(filtered.participants, filtered.adverse_events, date_window),
                width="stretch",
                key="enrollment_safety_overlay",
            )
        st.plotly_chart(make_data_quality_trend(filtered.daily_metrics), width="stretch", key="data_quality_trend")


if __name__ == "__main__":
    main()
