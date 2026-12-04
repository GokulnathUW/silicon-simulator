from pathlib import Path
import json

from fastapi import APIRouter
from enum import Enum
from pydantic import BaseModel

from database.utils import fetch_all

router = APIRouter(prefix="/questions", tags=["Questions"])

SIMULATION_DB_PATH = Path("data") / "simulations.db"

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
    saved_questions_query = "SELECT id, question_name, instructions, question_type, criteria FROM questions WHERE is_saved = 1 ORDER BY id"
    saved_questions = fetch_all(SIMULATION_DB_PATH, saved_questions_query)

    for question in saved_questions:
        question[4] = json.loads(question[4])

    return [
        SavedQuestionResponse(
            id=question[0],
            name=question[1],
            description=question[2],
            type=question[3],
            options=[QuestionOption(**option) for option in json.loads(question[4])]
        ) for question in saved_questions
    ]