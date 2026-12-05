
import json

from fastapi import APIRouter
from enum import Enum
from pydantic import BaseModel

from database.utils import fetch_all
from api.config import SIMULATION_DB_PATH

router = APIRouter(prefix="/questions", tags=["Questions"])

class QuestionType(str, Enum):
    NOUL = "noul"
    CHOICE = "choice"
    SCORE = "score"

class QuestionOption(BaseModel):
    label: str
    not_for: list[str]
    examples: list[str]

class SavedQuestionResponse(BaseModel):
    id: int
    name: str
    description: str
    type: QuestionType
    options: list[QuestionOption]

@router.get("/saved", response_model=list[SavedQuestionResponse])
def get_saved_questions():
    saved_questions_query = "SELECT id, name, description, type, options FROM questions WHERE is_saved = 1 ORDER BY id"
    saved_questions = fetch_all(SIMULATION_DB_PATH, saved_questions_query)

    saved_questions = [dict(question) for question in saved_questions]
    for question in saved_questions:
        question["options"] = json.loads(question["options"])

    return [SavedQuestionResponse(**question) for question in saved_questions]