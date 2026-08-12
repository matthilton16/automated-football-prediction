-- System of record for the automated football prediction pipeline.
-- SportMonks integer IDs are used as primary keys for leagues, teams, venues,
-- and fixtures so every downstream table joins on a stable external identity.

CREATE TABLE IF NOT EXISTS leagues (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    country TEXT
);

CREATE TABLE IF NOT EXISTS teams (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    short_code TEXT
);

CREATE TABLE IF NOT EXISTS venues (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT,
    latitude DOUBLE PRECISION,
    longitude DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS fixtures (
    id INTEGER PRIMARY KEY,
    league_id INTEGER NOT NULL REFERENCES leagues (id),
    season_id INTEGER NOT NULL,
    venue_id INTEGER REFERENCES venues (id),
    home_team_id INTEGER NOT NULL REFERENCES teams (id),
    away_team_id INTEGER NOT NULL REFERENCES teams (id),
    kickoff_utc TIMESTAMPTZ NOT NULL,
    home_goals INTEGER,
    away_goals INTEGER,
    result CHAR(1) CHECK (result IN ('H', 'D', 'A')),
    state TEXT NOT NULL,
    raw JSONB,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS fixtures_kickoff_idx ON fixtures (kickoff_utc);
CREATE INDEX IF NOT EXISTS fixtures_league_season_idx ON fixtures (league_id, season_id);

CREATE TABLE IF NOT EXISTS fixture_team_stats (
    fixture_id INTEGER NOT NULL REFERENCES fixtures (id),
    team_id INTEGER NOT NULL REFERENCES teams (id),
    location TEXT NOT NULL CHECK (location IN ('home', 'away')),
    shots_on_target DOUBLE PRECISION,
    shots_total DOUBLE PRECISION,
    possession DOUBLE PRECISION,
    passes DOUBLE PRECISION,
    tackles DOUBLE PRECISION,
    interceptions DOUBLE PRECISION,
    xg DOUBLE PRECISION,
    xg_conceded DOUBLE PRECISION,
    pressure_index_avg DOUBLE PRECISION,
    player_rating_avg DOUBLE PRECISION,
    minutes_allocation DOUBLE PRECISION,
    raw JSONB,
    PRIMARY KEY (fixture_id, team_id)
);

CREATE TABLE IF NOT EXISTS odds_snapshots (
    id BIGSERIAL PRIMARY KEY,
    fixture_id INTEGER NOT NULL REFERENCES fixtures (id),
    bookmaker_id INTEGER NOT NULL,
    bookmaker_name TEXT,
    market TEXT NOT NULL DEFAULT '1X2',
    home_odds DOUBLE PRECISION NOT NULL,
    draw_odds DOUBLE PRECISION NOT NULL,
    away_odds DOUBLE PRECISION NOT NULL,
    captured_at TIMESTAMPTZ NOT NULL,
    is_closing BOOLEAN NOT NULL DEFAULT FALSE,
    UNIQUE (fixture_id, bookmaker_id, market, captured_at)
);

CREATE INDEX IF NOT EXISTS odds_snapshots_fixture_idx ON odds_snapshots (fixture_id, captured_at);

CREATE TABLE IF NOT EXISTS feature_rows (
    fixture_id INTEGER PRIMARY KEY REFERENCES fixtures (id),
    model_version TEXT NOT NULL,
    features JSONB NOT NULL,
    built_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS model_runs (
    id UUID PRIMARY KEY,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    trained_on_seasons INTEGER[],
    lookback_matches INTEGER NOT NULL,
    elo_k DOUBLE PRECISION NOT NULL,
    metrics JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS predictions (
    id BIGSERIAL PRIMARY KEY,
    fixture_id INTEGER NOT NULL REFERENCES fixtures (id),
    model_run_id UUID NOT NULL REFERENCES model_runs (id),
    p_home DOUBLE PRECISION NOT NULL,
    p_draw DOUBLE PRECISION NOT NULL,
    p_away DOUBLE PRECISION NOT NULL,
    predicted_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (fixture_id, model_run_id)
);

CREATE TABLE IF NOT EXISTS bets (
    id BIGSERIAL PRIMARY KEY,
    prediction_id BIGINT NOT NULL REFERENCES predictions (id),
    fixture_id INTEGER NOT NULL REFERENCES fixtures (id),
    selection CHAR(1) NOT NULL CHECK (selection IN ('H', 'D', 'A')),
    decimal_odds DOUBLE PRECISION NOT NULL,
    model_probability DOUBLE PRECISION NOT NULL,
    expected_value DOUBLE PRECISION NOT NULL,
    kelly_fraction DOUBLE PRECISION NOT NULL,
    stake DOUBLE PRECISION NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN ('proposed', 'placed', 'won', 'lost', 'void', 'skipped')
    ),
    pnl DOUBLE PRECISION,
    placed_at TIMESTAMPTZ,
    settled_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS bets_status_idx ON bets (status);
CREATE INDEX IF NOT EXISTS bets_fixture_idx ON bets (fixture_id);

CREATE TABLE IF NOT EXISTS evaluations (
    id BIGSERIAL PRIMARY KEY,
    model_run_id UUID NOT NULL REFERENCES model_runs (id),
    league_id INTEGER REFERENCES leagues (id),
    n_matches INTEGER NOT NULL,
    accuracy DOUBLE PRECISION,
    log_loss DOUBLE PRECISION,
    brier DOUBLE PRECISION,
    roi DOUBLE PRECISION,
    n_bets INTEGER,
    evaluated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
