-- Simulation campaigns, questions, and simulation runs.

CREATE TABLE IF NOT EXISTS campaigns (
    id INTEGER PRIMARY KEY,
    name TEXT,
    description TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    is_saved INTEGER NOT NULL DEFAULT 0 CHECK (is_saved IN (0, 1))
);

CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY,
    name TEXT,
    type TEXT,
    description TEXT,
    options TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    is_saved INTEGER NOT NULL DEFAULT 0 CHECK (is_saved IN (0, 1))
);

CREATE TABLE IF NOT EXISTS campaign_questions (
    campaign_id INTEGER NOT NULL,
    question_id INTEGER NOT NULL,
    PRIMARY KEY (campaign_id, question_id),
    FOREIGN KEY (campaign_id) REFERENCES campaigns (id),
    FOREIGN KEY (question_id) REFERENCES questions (id)
);

CREATE TABLE IF NOT EXISTS simulations (
    id INTEGER PRIMARY KEY,
    name TEXT,

    -- Inference configuration
    provider_name TEXT NOT NULL,
    model_name TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    config_json TEXT,

    -- Population selection
    persona_filters_json TEXT NOT NULL,

    -- Execution
    status TEXT NOT NULL DEFAULT 'queued',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    started_at TEXT,
    completed_at TEXT,

    -- Metadata
    input_tokens INTEGER,
    output_tokens INTEGER,
    cache TEXT NOT NULL DEFAULT 'none',
    success_rate REAL NOT NULL DEFAULT 0,
    -- estimated_cost REAL,
    total_time_seconds REAL NOT NULL DEFAULT 0,
    error_message TEXT
);

CREATE TABLE IF NOT EXISTS simulation_persona_results (
    -- Identifiers
    simulation_id INTEGER NOT NULL,
    persona_id INTEGER NOT NULL,
    campaign_id INTEGER NOT NULL,
    question_id INTEGER NOT NULL,

    -- Status
    status TEXT NOT NULL DEFAULT 'pending',
    error_message TEXT,

    -- Results
    response_json TEXT,
    started_at TEXT NOT NULL DEFAULT (datetime('now')),
    completed_at TEXT,


    PRIMARY KEY (simulation_id, persona_id, campaign_id, question_id),
    FOREIGN KEY (campaign_id) REFERENCES campaigns (id),
    FOREIGN KEY (simulation_id) REFERENCES simulations (id),
    FOREIGN KEY (question_id) REFERENCES questions (id)
);

CREATE TABLE IF NOT EXISTS simulation_personas (
    simulation_id INTEGER NOT NULL,
    persona_id INTEGER NOT NULL,
    attributes_json TEXT NOT NULL,
    PRIMARY KEY (simulation_id, persona_id),
    FOREIGN KEY (simulation_id) REFERENCES simulations(id)
);

CREATE TABLE IF NOT EXISTS simulation_complete_results (
    simulation_id INTEGER NOT NULL,
    campaign_id INTEGER NOT NULL,
    question_id INTEGER NOT NULL,

    status TEXT NOT NULL DEFAULT 'pending',

    response_json TEXT,
    started_at TEXT NOT NULL DEFAULT (datetime('now')),
    completed_at TEXT,

    PRIMARY KEY (simulation_id, campaign_id, question_id),
    FOREIGN KEY (simulation_id) REFERENCES simulations (id),
    FOREIGN KEY (campaign_id) REFERENCES campaigns (id),
    FOREIGN KEY (question_id) REFERENCES questions (id)
);

CREATE TABLE IF NOT EXISTS simulation_campaigns (
    simulation_id INTEGER NOT NULL,
    campaign_id INTEGER NOT NULL,
    PRIMARY KEY (simulation_id, campaign_id),
    FOREIGN KEY (simulation_id) REFERENCES simulations (id),
    FOREIGN KEY (campaign_id) REFERENCES campaigns (id)
);
