# Clinical Research Analytics Dashboard

Interactive clinical trial analytics dashboard built with Python, Streamlit, Plotly, and PostgreSQL.

[Open the Streamlit app](https://clinical-research-analytics-dashboard-ke5cgqnqnrmpqqnizuezca.streamlit.app/)

## What It Includes

- Clinical trial progress visualization with enrollment attainment, timeline, and milestone risk
- Patient enrollment tracking with cumulative enrollment, funnel analytics, site leaderboard, and demographics
- Adverse event monitoring with severity, seriousness, event rates, trends, and recent-event table
- Interactive KPI analytics for randomized patients, screened patients, visits, deviations, query backlog, and data lag
- Time-series trend views for enrollment, safety events, and data quality
- PostgreSQL schema and automatic sample-data seeding for a portfolio of fictional studies

## Run Locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
docker compose up -d postgres
$env:DATABASE_URL = "postgresql+psycopg://clinical:clinical@localhost:5432/clinical_research"
streamlit run app.py
```

The app creates the schema from `sql/schema.sql` and seeds sample data the first time it sees an empty PostgreSQL database.

If PostgreSQL is not running, the app still opens in demo mode with the same synthetic dataset so the dashboard can be reviewed quickly.

## Database

Default local connection:

```text
postgresql+psycopg://clinical:clinical@localhost:5432/clinical_research
```

Tables:

- `trials`
- `sites`
- `participants`
- `adverse_events`
- `milestones`
- `daily_metrics`

Set `DATABASE_URL` or add `.streamlit/secrets.toml`:

```toml
database_url = "postgresql+psycopg://clinical:clinical@localhost:5432/clinical_research"
```

All included patient and safety data is synthetic and intended for portfolio demonstration only.
