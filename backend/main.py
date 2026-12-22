
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

BASE_DIR      = Path(__file__).resolve().parent
RESULTS_PATH  = BASE_DIR / "artifacts" / "results.json"

app = FastAPI(
    title="Localized Energy Consumption Forecasting API",
    description=(
        "Backend for the MSc dissertation: 'The Impact of Novel Time-Series "
        "Feature Engineering on the Prediction  "
        " Serves pre-computed pipeline results "
        "including RMSE/MAE/MAPE metrics, SHAP feature importance, and "
        "actual-vs-predicted chart data."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def load_results() -> dict:
    
    if not RESULTS_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail=(
                "Results not found. Run 'python pipeline.py' inside the backend/ "
                "folder first to generate artifacts/results.json."
            ),
        )
    with open(RESULTS_PATH) as f:
        return json.load(f)


# ── Endpoints ───────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "status": "running",
        "message": "Energy Forecasting API is running. See /docs for all endpoints.",
        "pipeline_ready": RESULTS_PATH.exists(),
    }


@app.get("/api/overview")
def get_overview():
    
    return load_results()["overview"]


@app.get("/api/feature-engineering")
def get_feature_engineering():
    
    return load_results()["feature_engineering"]


@app.get("/api/results")
def get_results():
    
    data = load_results()
    return {
        "results":             data["results"],
        "improvement_summary": data["improvement_summary"],
    }


@app.get("/api/feature-importance")
def get_feature_importance():
    
    return load_results()["shap_importance"]


@app.get("/api/significance")
def get_significance():
    
    return load_results()["significance"]


@app.get("/api/forecast-chart")
def get_forecast_chart():
    """Actual vs predicted values for the final 200 test-set observations."""
    return load_results()["forecast_chart"]


@app.get("/api/references")
def get_references():
    
    return load_results()["references"]


@app.get("/api/dashboard")
def get_dashboard():
    
    return load_results()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
