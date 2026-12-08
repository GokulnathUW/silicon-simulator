from pathlib import Path
from fastapi import FastAPI

from api.routes import campaigns, questions, simulations, data_sources, models

app = FastAPI(
    title="Persona Simulation API",
    version="0.1.0",
)

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8080",
                   "https://id-preview--a68fb8c9-6351-4f69-8bde-b1a54560538a.lovable.app"],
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
