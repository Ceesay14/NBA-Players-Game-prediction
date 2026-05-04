from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import asyncio
from concurrent.futures import ThreadPoolExecutor
from predictor import predict_next
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="NBA Player Prediction API",
    description="XGBoost-based NBA player stats prediction",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

executor = ThreadPoolExecutor(max_workers=4)


class PredictionResponse(BaseModel):
    player: str
    predictions: dict
    last_game_date: str
    games_used: int


@app.get("/", tags=["Health"])
async def root():
    return {
        "status": "🏀 NBA Prediction API Running",
        "endpoints": {
            "predict": "/predict/{player_name}",
            "health": "/health",
            "docs": "/docs"
        }
    }


@app.get("/health", tags=["Health"])
async def health():
    return {"status": "healthy", "service": "NBA Prediction API"}


@app.get("/predict/{player_name}", response_model=PredictionResponse, tags=["Predictions"])
async def predict(player_name: str):
    try:
        logger.info(f"Prediction request for: {player_name}")
        
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            executor,
            predict_next,
            player_name,
            True
        )
        
        logger.info(f"✓ Prediction successful for {player_name}")
        return result
        
    except ValueError as e:
        logger.error(f"ValueError: {str(e)}")
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
async def predict_post(player_name: str):
    return await predict(player_name)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)