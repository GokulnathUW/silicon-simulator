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
        mark_simulation_succeeded(simulation_id, model_name, metrics)

        pass

    except Exception as e:
        print(e)
        # Mark simulation as failed
        mark_simulation_failed(simulation_id, str(e))
        raise e

# Updates simulation status
def mark_simulation_running(simulation_id: int) -> None:
    execute_query(SIMULATION_DB_PATH, "UPDATE simulations SET status = 'running', started_at = datetime('now') WHERE id = ?", (simulation_id,))

def mark_simulation_succeeded(simulation_id: int, model_name: str, metrics: dict[str, int]) -> None:
    params = {
        "success_rate": metrics["success_rate"],
        "input_tokens": metrics["input_tokens"],
        "output_tokens": metrics["output_tokens"],
        "total_time_seconds": metrics["total_time_seconds"],
        "cache": None
    }
    if model_name.lower() == "openai":
        cache_hit_rate = metrics.get("cached_reads") / metrics.get("input_tokens")
        cache_reuse_rate = metrics.get("cached_reads") / metrics.get("cached_writes")
        params["cache"] = json.dumps({
            "hit_rate": cache_hit_rate,
            "reuse_rate": cache_reuse_rate
        })
                
    update_query = """
    UPDATE simulations 
    SET status = 'succeeded', 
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
        (params["success_rate"], params["input_tokens"], params["output_tokens"], params["cache"], params["total_time_seconds"], simulation_id),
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
