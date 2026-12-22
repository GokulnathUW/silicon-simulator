from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.config import MODEL_INFO_DB_PATH
from api.routes import campaigns, questions, simulations, data_sources, models
from database.models_db import ensure_models_database


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create the models database when the API starts."""
    ensure_models_database(MODEL_INFO_DB_PATH)
    yield


app = FastAPI(
    title="Persona Simulation API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8080",
        "https://id-preview--a68fb8c9-6351-4f69-8bde-b1a54560538a.lovable.app",
        "https://simulator.crowdtwin.workers.dev",
        "https://crowdtwin-hpe3t7bcsa-uc.a.run.app",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Saving a campaign
app.include_router(campaigns.router)

# Saving a question
app.include_router(questions.router)

# Running a simulation and polling for results
app.include_router(simulations.router)

# Fetching data source information
app.include_router(data_sources.router)

# Fetching model information
app.include_router(models.router)


@app.get("/health")
def health_check():
    return {"status": "healthy"}
