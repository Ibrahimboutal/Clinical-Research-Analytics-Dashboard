CREATE TABLE IF NOT EXISTS trials (
    trial_id TEXT PRIMARY KEY,
    protocol_id TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    phase TEXT NOT NULL,
    indication TEXT NOT NULL,
    sponsor TEXT NOT NULL,
    principal_investigator TEXT NOT NULL,
    status TEXT NOT NULL,
    start_date DATE NOT NULL,
    planned_end_date DATE NOT NULL,
    target_enrollment INTEGER NOT NULL CHECK (target_enrollment > 0),
    active_sites INTEGER NOT NULL CHECK (active_sites > 0)
);

CREATE TABLE IF NOT EXISTS sites (
    site_id TEXT PRIMARY KEY,
    trial_id TEXT NOT NULL REFERENCES trials(trial_id) ON DELETE CASCADE,
    site_name TEXT NOT NULL,
    country TEXT NOT NULL,
    region TEXT NOT NULL,
    activation_date DATE NOT NULL,
    status TEXT NOT NULL,
    target_enrollment INTEGER NOT NULL CHECK (target_enrollment >= 0)
);

CREATE TABLE IF NOT EXISTS participants (
    participant_id TEXT PRIMARY KEY,
    trial_id TEXT NOT NULL REFERENCES trials(trial_id) ON DELETE CASCADE,
    site_id TEXT NOT NULL REFERENCES sites(site_id) ON DELETE CASCADE,
    screening_date DATE NOT NULL,
    consent_date DATE,
    randomization_date DATE,
    status TEXT NOT NULL,
    cohort TEXT NOT NULL,
    age_group TEXT NOT NULL,
    sex TEXT NOT NULL,
    risk_score NUMERIC(5, 2) NOT NULL CHECK (risk_score >= 0 AND risk_score <= 1),
    visit_compliance NUMERIC(5, 2) NOT NULL CHECK (visit_compliance >= 0 AND visit_compliance <= 1)
);

CREATE TABLE IF NOT EXISTS adverse_events (
    event_id TEXT PRIMARY KEY,
    trial_id TEXT NOT NULL REFERENCES trials(trial_id) ON DELETE CASCADE,
    site_id TEXT NOT NULL REFERENCES sites(site_id) ON DELETE CASCADE,
    participant_id TEXT NOT NULL REFERENCES participants(participant_id) ON DELETE CASCADE,
    event_date DATE NOT NULL,
    ae_term TEXT NOT NULL,
    severity TEXT NOT NULL,
    serious BOOLEAN NOT NULL,
    relatedness TEXT NOT NULL,
    outcome TEXT NOT NULL,
    action_taken TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS milestones (
    milestone_id TEXT PRIMARY KEY,
    trial_id TEXT NOT NULL REFERENCES trials(trial_id) ON DELETE CASCADE,
    milestone_name TEXT NOT NULL,
    target_date DATE NOT NULL,
    completed_date DATE,
    status TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS daily_metrics (
    metric_date DATE NOT NULL,
    trial_id TEXT NOT NULL REFERENCES trials(trial_id) ON DELETE CASCADE,
    screened INTEGER NOT NULL CHECK (screened >= 0),
    enrolled INTEGER NOT NULL CHECK (enrolled >= 0),
    randomized INTEGER NOT NULL CHECK (randomized >= 0),
    completed_visits INTEGER NOT NULL CHECK (completed_visits >= 0),
    protocol_deviations INTEGER NOT NULL CHECK (protocol_deviations >= 0),
    query_backlog INTEGER NOT NULL CHECK (query_backlog >= 0),
    data_entry_lag_days NUMERIC(5, 1) NOT NULL CHECK (data_entry_lag_days >= 0),
    PRIMARY KEY (metric_date, trial_id)
);

CREATE INDEX IF NOT EXISTS idx_sites_trial_id ON sites(trial_id);
CREATE INDEX IF NOT EXISTS idx_participants_trial_id ON participants(trial_id);
CREATE INDEX IF NOT EXISTS idx_participants_site_id ON participants(site_id);
CREATE INDEX IF NOT EXISTS idx_adverse_events_trial_date ON adverse_events(trial_id, event_date);
CREATE INDEX IF NOT EXISTS idx_adverse_events_severity ON adverse_events(severity);
CREATE INDEX IF NOT EXISTS idx_daily_metrics_trial_date ON daily_metrics(trial_id, metric_date);
