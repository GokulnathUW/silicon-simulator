
from pathlib import Path
from typing import List
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from database.utils import fetch_all

MODEL_INFO_DB_PATH = Path("data") / "models.db"

router = APIRouter(
    prefix="/models",
    tags=["Models"],
)

class Model(BaseModel):
    id: int
    name: str


class ModelResponse(BaseModel):
    id: int
    name: str
    models: list[Model]

@router.get("/", response_model=list[ModelResponse])
def get_models():
    """Get all available models."""
    if not MODEL_INFO_DB_PATH.is_file():
        raise HTTPException(status_code=404, detail="Models database not found")

    available_models_query = """
    SELECT m.model_id, m.model_name, p.provider_name, p.provider_id
    FROM llm_models m
    INNER JOIN llm_providers p ON m.provider_id = p.provider_id
    WHERE m.is_active = 1
    """
    available_models = fetch_all(MODEL_INFO_DB_PATH, available_models_query)

    model_response = {}
    for model_id, model_name, provider_name, provider_id in available_models:
        if provider_name not in model_response:
            model_response[provider_name] = {"id": provider_id, "name": provider_name, "models": []}
        model_response[provider_name]["models"].append({"id": model_id, "name": model_name})
    
    return list(model_response.values())