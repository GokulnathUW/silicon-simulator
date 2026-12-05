
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from api.config import MODEL_INFO_DB_PATH
from database.utils import fetch_all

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
    SELECT m.id, m.name, p.name AS provider_name, p.id AS provider_id
    FROM llm_models m
    INNER JOIN llm_providers p ON m.provider_id = p.id
    WHERE m.is_active = 1
    """
    available_models = fetch_all(MODEL_INFO_DB_PATH, available_models_query)

    model_response = {}
    for model in available_models:
        provider_name = model["provider_name"]
        
        if provider_name not in model_response:
            model_response[provider_name] = ModelResponse(id=model["provider_id"], name=provider_name, models=[])
        model_response[provider_name].models.append(Model(id=model["id"], name=model["name"]))
    
    return [ModelResponse(**model.model_dump()) for model in model_response.values()]