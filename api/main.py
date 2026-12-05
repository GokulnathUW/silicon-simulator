from pathlib import Path
from fastapi import FastAPI

from api.routes import campaigns, questions, simulations, data_sources, models

app = FastAPI(
    title="Persona Simulation API",
    version="0.1.0",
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
