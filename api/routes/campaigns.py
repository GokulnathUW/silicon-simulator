from pathlib import Path

from fastapi import APIRouter
from pydantic import BaseModel

from database.utils import fetch_all

router = APIRouter(prefix="/campaigns", tags=["Campaigns"])

SIMULATION_DB_PATH = Path("data") / "simulations.db"

class SavedCampaignResponse(BaseModel):
    id: int
    name: str
    description: str


@router.get("/saved", response_model=list[SavedCampaignResponse])
def get_saved_campaigns():
    saved_campaigns_query = "SELECT id, name, description FROM campaigns WHERE is_saved = 1 ORDER BY id"
    saved_campaigns = fetch_all(SIMULATION_DB_PATH, saved_campaigns_query)
    return [SavedCampaignResponse(id=campaign[0], name=campaign[1], description=campaign[2]) for campaign in saved_campaigns]