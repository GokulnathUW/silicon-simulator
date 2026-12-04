""" API routes for simulations."""

# TODO: Campaigns and questions are inserted one at a time. This is inefficient.

from typing import Any
from pathlib import Path
import json
import sqlite3
from hashlib import sha256

from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel

import dotenv
dotenv.load_dotenv()

from config import setting_path 
from database.utils import fetch_one, fetch_all
from simulation.orchestrator import run_simulation

router = APIRouter(prefix="/simulations", tags=["Simulations"])

SIMULATION_DB_PATH = Path("data") / "simulations.db"
CURRENT_PROMPT_VERSION = setting_path.get("current_prompt_version")


# Request models

class Filter(BaseModel):
    column: str
    type: str
    min: int | float | None = None
    max: int | float | None = None
    values: list[Any] | None = None


class PersonaConfig(BaseModel):
    data_source_id: str
    table: str
    persona_column: str
    retained_columns: list[str]
    filters: list[Filter]
    max_personas: int | None = None


class QuestionOption(BaseModel):
    label: str
    not_for: list[str]
    examples: list[str]


class Question(BaseModel):
    id: int | None = None
    name: str
    description: str
    type: str
    options: list[QuestionOption]
    is_saved: bool = False
    is_new: bool = True


class Campaign(BaseModel):
    id: int | None = None
    name: str
    description: str
    is_saved: bool = False
    is_new: bool = True
    questions: list[Question]


class SimulationPayload(BaseModel):
    name: str
    provider: str
    model: str
    persona: PersonaConfig
    campaigns: list[Campaign]


# Response models

class SimulationCreatedResponse(BaseModel):
    id: int


class QuestionResult(BaseModel):
    id: int
    name: str
    type: str
    options: list[str]
    result: float | list[int]


class CampaignResult(BaseModel):
    id: int
    name: str
    questions: list[QuestionResult]


class SimulationResponse(BaseModel):
    id: int
    status: str
    pending: int | None = None
    total_count: int | None = None
    error: str | None = None
    results: list[CampaignResult] | None = None

# Endpoints

def hash_question(question: Question) -> str:
    q_dict = question.model_dump(mode="json")
    options_sorted = sorted(q_dict["options"], key=lambda x: x["label"])
    options_json = json.dumps(options_sorted, sort_keys=True)

    payload = f"{q_dict['name']}{q_dict['type']}{q_dict['description']}{options_json}"
    return sha256(payload.encode("utf-8")).hexdigest()


def persona_simulation(payload: SimulationPayload):
    config = payload.persona.model_dump(exclude={"filters"})
    filters = [f.model_dump() for f in payload.persona.filters]

    config_json = json.dumps(config)
    persona_filters_json = json.dumps(filters)

    new_questions = {} # Hash-based lookup for copy-pasted questions.
    with sqlite3.connect(SIMULATION_DB_PATH) as db:
        # 1. Insert the simulation into the database
        cursor = db.execute(
            """
            INSERT INTO simulations (simulation_name, provider_name, model_name, prompt_version, config_json, persona_filters_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (payload.name, payload.provider, payload.model, CURRENT_PROMPT_VERSION, config_json, persona_filters_json)
        )
        simulation_id = cursor.lastrowid

        # 2. Insert new campaigns and link all campaigns to simulation
        for campaign in payload.campaigns:
            if campaign.is_new:
                # Insert new campaign into the database
                cursor = db.execute(
                    """
                    INSERT INTO campaigns (name, description, is_saved)
                    VALUES (?, ?, ?)
                    """,
                    (campaign.name, campaign.description, campaign.is_saved)
                )
                campaign_id = cursor.lastrowid
            else:
                if campaign.id is None:
                    raise HTTPException(status_code=422, detail="An existing campaign must have an ID.")
                campaign_id = campaign.id

            # Link campaign to simulation
            cursor = db.execute(
                "INSERT INTO simulation_campaigns (simulation_id, campaign_id) VALUES (?, ?)",
                (simulation_id, campaign_id)
            )

            # 3. Insert new questions and link all questions to campaign
            for question in campaign.questions:
                # Insert new question into the database
                if question.is_new:
                    question_hash = hash_question(question)
                    if question_hash in new_questions:
                        question_id = new_questions[question_hash]
                    else:
                        criteria_json = json.dumps([option.model_dump() for option in question.options])
                        cursor = db.execute(
                            """
                            INSERT INTO questions (question_name, question_type, instructions, criteria, is_saved)
                            VALUES (?, ?, ?, ?, ?)
                            """,
                            (question.name, question.type, question.description, criteria_json, question.is_saved)
                        )
                        question_id = cursor.lastrowid
                        new_questions[question_hash] = question_id
                else:
                    if question.id is None:
                        raise HTTPException(status_code=422, detail="An existing question must have an ID.")
                    question_id = question.id

                # Link question to campaign
                cursor = db.execute(
                    "INSERT INTO campaign_questions (campaign_id, question_id) VALUES (?, ?)",
                    (campaign_id, question_id)
                )

    return simulation_id

@router.post("/", response_model=SimulationCreatedResponse)
def create_simulation(payload: SimulationPayload, background_tasks: BackgroundTasks):
    # Get the simulation ID
    simulation_id = persona_simulation(payload)

    # Add the simulation to the background tasks
    background_tasks.add_task(run_simulation, simulation_id)
    return SimulationCreatedResponse(id=simulation_id)


@router.get(f"/{id}", response_model=SimulationResponse)
def get_simulation(id: int):
    status_query = "SELECT status FROM simulations WHERE simulation_id = ?"
    status = fetch_one(SIMULATION_DB_PATH, status_query, (id,))

    # Return 404 if simulation not found.
    if status is None:
        raise HTTPException(status_code=404, detail="Simulation not found")

    status = status[0]

    # If simulation hasn't started yet, return queued.
    if status == "queued":
        return SimulationResponse(id=id, status="queued")

    # If simulation is running, return the number of pending and total personas.
    if status == "running":
        counts_query = """
            SELECT
                COUNT(DISTINCT persona_id),
                COUNT(DISTINCT CASE WHEN status = 'pending' THEN persona_id END)
            FROM simulation_persona_results
            WHERE simulation_id = ?
        """
        counts = fetch_all(SIMULATION_DB_PATH, counts_query, (id,))

        return SimulationResponse(id=id, status="running", pending=counts[1], total_count=counts[0])

    # If simulation is a success, return the results.
    if status[0] == "success":
        results_query = """
            SELECT
                scr.campaign_id,
                c.name,
                scr.question_id,
                q.question_name,
                q.question_type,
                q.criteria,
                scr.response_json
            FROM simulation_complete_results scr
            JOIN campaigns c ON c.id = scr.campaign_id
            JOIN questions q ON q.id = scr.question_id
            WHERE scr.simulation_id = ?
            ORDER BY scr.campaign_id, scr.question_id
        """
        results = fetch_all(SIMULATION_DB_PATH, results_query, (id,))

        campaign_results = {}
        for row in results:
            campaign_id, campaign_name, question_id, question_name, question_type, criteria, response_json = row

            # Add new campaign to the results.
            if campaign_id not in campaign_results:
                campaign_results[campaign_id] = {
                    "campaign_id": campaign_id,
                    "name": campaign_name,
                    "questions": []
                }

            options = [option["label"] for option in json.loads(criteria)]
            stored_result = json.loads(response_json)

            # Modify result based on question type.
            if question_type == "choice":
                result = [int(stored_result.get(option, 0)) for option in options]
            else:
                result = float(stored_result)

            # Append this question's result to the campaign's results.
            campaign_results[campaign_id]["questions"].append({
                "id": question_id,
                "name": question_name,
                "type": question_type,
                "options": options,
                "result": result
            })

        return SimulationResponse(
            id=id,
            status="completed",
            results=list(campaign_results.values())
        )

    # If simulation is a failure, return the error.
    if status == "failure":
        # TODO: Implement simulation error storage and retrieval.
        return SimulationResponse(id=id, status="failed")

    raise HTTPException(status_code=500, detail=f"Unknown simulation status: {status}")
