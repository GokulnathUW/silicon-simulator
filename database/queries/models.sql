-- Providers and models table definitions.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS llm_providers (
    provider_id INTEGER PRIMARY KEY,
    provider_name TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT (datetime('now')),

    UNIQUE(provider_name)
);

CREATE TABLE IF NOT EXISTS llm_models (
    provider_id INTEGER NOT NULL,
    model_id INTEGER PRIMARY KEY,
    model_name TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT (datetime('now')),

    UNIQUE(provider_id, model_name),
    FOREIGN KEY (provider_id) REFERENCES llm_providers (provider_id)
);

-- Triggers to ensure that models are turned inactive if their provider is turned inactive or deleted.
CREATE TRIGGER IF NOT EXISTS deactivate_models_on_provider_inactive
AFTER UPDATE OF is_active ON llm_providers
WHEN NEW.is_active = 0
BEGIN
    UPDATE llm_models
    SET is_active = 0
    WHERE provider_id = NEW.provider_id;
END;

CREATE TRIGGER IF NOT EXISTS deactivate_models_on_provider_deleted
AFTER DELETE ON llm_providers
BEGIN
    UPDATE llm_models
    SET is_active = 0
    WHERE provider_id = OLD.provider_id;
END;

