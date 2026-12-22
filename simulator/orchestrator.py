from database.utils import (
    get_db_path,
    connect_sqlite,
    execute_query,
    fetch_one,
)

from simulator.inference.openai import run_simulation_with_openai
from simulator.inference.typesafe import run_simulation_with_typesafe

from simulator.user_inputs import fetch_personas, fetch_questions, fetch_campaigns
from simulator.result_writer import aggregate_final_results

from config import SIMULATION_DB_PATH
import json

# SIMULATION_DB_PATH = "data/tests.db"
# Coordinates the entire pipeline
async def run_simulation(simulation_id: int) -> None:
    try:
        # 1. Mark simulation as running
        mark_simulation_running(simulation_id)

        # 2. Fetch simulation configuration
        simulation_config_query = "SELECT provider_name,model_name, persona_filters_json, config_json FROM simulations WHERE id = ?"
        simulation_config = fetch_one(SIMULATION_DB_PATH, simulation_config_query, (simulation_id,))

        if simulation_config is None:
            raise ValueError(f"Simulation config not found for simulation_id: {simulation_id}")

        provider_name = simulation_config["provider_name"]
        model_name = simulation_config["model_name"]

        # 3. Prepare persona config
        config = json.loads(simulation_config["config_json"])

        data_source_id = config["data_source_id"]
        persona_db_path = get_db_path(data_source_id)

        if not persona_db_path.is_file():
            raise ValueError(f"Data source {persona_db_path} not found")

        retained_columns = config["retained_columns"]
        selected_columns = {
            "id": retained_columns.get("primary_key"),
            "persona_column": config["persona_column"],
            "other_columns": retained_columns.get("columns", [])
        }

        filters = []
        for filter in json.loads(simulation_config["persona_filters_json"]):
            values = filter.get("values") if filter.get("type") != "slider" else [filter.get("min"), filter.get("max")]

            filters.append({
                "column": filter.get("column"),
                "type": filter.get("type"),
                "values": values
            })

        # 4. Fetch personas
        personas = fetch_personas(persona_db_path, config["table"], filters, selected_columns, config.get("max_personas"))

        # 5. Fetch campaigns
        campaigns = fetch_campaigns(SIMULATION_DB_PATH, simulation_id)

        # 6. Fetch questions
        questions = fetch_questions(SIMULATION_DB_PATH, simulation_id)


        # 7. Initialize persona results as pending
        print([(question["campaign_id"], question["id"]) for question in questions])
        with connect_sqlite(SIMULATION_DB_PATH) as conn:
            for persona in personas:
                rows = []
                for question in questions:
                    rows.append((simulation_id, persona["id"], question["campaign_id"], question["id"], "pending"))

                persona_frame_query = """
                INSERT INTO simulation_persona_results (simulation_id, persona_id, campaign_id, question_id, status)
                VALUES (?, ?, ?, ?, ?)
                """ 
                conn.executemany(persona_frame_query, rows)

        rows = [(simulation_id, question["campaign_id"], question["id"], "pending") for question in questions]
            
        complete_frame_query = """
        INSERT INTO simulation_complete_results (simulation_id, campaign_id, question_id, status)
        VALUES (?, ?, ?, ?)
        """
        execute_query(SIMULATION_DB_PATH, complete_frame_query, rows, many=True)


        # 8. Call inference engine
        if provider_name.lower() == "openai":
            metrics = await run_simulation_with_openai(
                simulation_id, model_name, personas, campaigns, questions
            )
        elif provider_name.lower() == "typesafe":
            metrics = await run_simulation_with_typesafe(
                simulation_id, model_name, personas, campaigns, questions
            )
        else:
            raise ValueError(f"Invalid provider name: {provider_name}")

        # 9. Write aggregated results to database
        results = aggregate_final_results(simulation_id) # TODO: Implement this function

        # 11. Save persona snapshot to database
        persona_snapshot_query = "INSERT INTO simulation_personas (simulation_id, persona_id, attributes_json) VALUES (?, ?, ?)"

        persona_snapshots = [(simulation_id, persona["id"], json.dumps(persona["attributes"])) for persona in personas]
        execute_query(SIMULATION_DB_PATH, persona_snapshot_query, persona_snapshots, many=True)

        # 12. Mark simulation as succeeded
        mark_simulation_succeeded(
            simulation_id,
            provider_name,
            simulation_metrics(provider_name, metrics),
        )

        pass

    except Exception as e:
        print(e)
        # Mark simulation as failed
        mark_simulation_failed(simulation_id, str(e))
        raise e

# Updates simulation status
def mark_simulation_running(simulation_id: int) -> None:
    execute_query(SIMULATION_DB_PATH, "UPDATE simulations SET status = 'running', started_at = datetime('now') WHERE id = ?", (simulation_id,))

def simulation_metrics(provider_name: str, metrics: object) -> dict[str, float | int]:
    """Normalize TypeSafe and OpenAI run stats into the columns stored on simulations."""
    if provider_name.lower() == "openai":
        successes = int(metrics["total_successes"])
        failures = int(metrics["total_failures"])
        input_tokens = int(metrics["total_input_tokens"])
        output_tokens = int(metrics["total_output_tokens"])
        cached_reads = int(metrics.get("total_cached_reads") or 0)
        cached_writes = int(metrics.get("total_cached_writes") or 0)
        total_time_seconds = float(metrics["total_time_seconds"])
    else:
        successes = int(metrics.successes)
        failures = int(metrics.failures)
        input_tokens = int(metrics.input_tokens)
        output_tokens = int(metrics.output_tokens)
        cached_reads = 0
        cached_writes = 0
        total_time_seconds = float(metrics.total_time_seconds)

    total = successes + failures
    return {
        "success_rate": (successes / total) if total else 0.0,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_time_seconds": total_time_seconds,
        "cached_reads": cached_reads,
        "cached_writes": cached_writes,
    }


def mark_simulation_succeeded(simulation_id: int, provider_name: str, metrics: dict[str, float | int]) -> None:
    cache = "none"
    if provider_name.lower() == "openai":
        input_tokens = metrics["input_tokens"]
        cached_reads = metrics["cached_reads"]
        cached_writes = metrics["cached_writes"]
        cache = json.dumps({
            "hit_rate": (cached_reads / input_tokens) if input_tokens else 0.0,
            "reuse_rate": (cached_reads / cached_writes) if cached_writes else 0.0,
        })

    update_query = """
    UPDATE simulations 
    SET status = 'success', 
    completed_at = datetime('now'), 
    success_rate = ?,
    input_tokens = ?, 
    output_tokens = ?, 
    cache = ?,
    total_time_seconds = ?
    WHERE id = ?
    """ 

    execute_query(
        SIMULATION_DB_PATH, update_query,
        (metrics["success_rate"], metrics["input_tokens"], metrics["output_tokens"], cache, metrics["total_time_seconds"], simulation_id),
        )

def mark_simulation_failed(simulation_id: int, error_message: str) -> None:
    """Store a simulation failure and its error message."""
    execute_query(
        SIMULATION_DB_PATH,
        """
        UPDATE simulations
        SET status = 'failed', error_message = ?, completed_at = datetime('now')
        WHERE id = ?
        """,
        (error_message, simulation_id),
    )
