from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import time
import json
import os
import sys

# Ensure root is in path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

try:
    from bot_detector.api.schemas import ScoreRequest, ScoreResponse
    from bot_detector.models.ensemble import BotDetector
    from bot_detector.decision.engine import DecisionEngine
except ImportError:
    from api.schemas import ScoreRequest, ScoreResponse
    from models.ensemble import BotDetector
    from decision.engine import DecisionEngine

detector: BotDetector = None
decision_engine: DecisionEngine = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector, decision_engine
    # Load models
    detector = BotDetector()
    decision_engine = DecisionEngine()
    yield

app = FastAPI(title="Mouse Bot Detector API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/v1/score", response_model=ScoreResponse)
async def score_session(request: ScoreRequest):
    start_time = time.perf_counter()
    try:
        raw_events = [e.model_dump() for e in request.events]
        result = detector.predict(raw_events, request.target_x, request.target_y)
        decision = decision_engine.decide(result['score'], request.session_id)
        
        latency = (time.perf_counter() - start_time) * 1000
        
        response = ScoreResponse(
            session_id=request.session_id,
            score=result['score'],
            stage=result['stage'],
            triggered_rules=result['triggered_rules'],
            xgb_score=result['xgb_score'],
            transformer_score=result['transformer_score'],
            confidence=result['confidence'],
            action=decision['action'],
            latency_ms=latency
        )
        
        # Log request
        print(json.dumps({
            "session_id": request.session_id,
            "score": result['score'],
            "action": decision['action'],
            "latency_ms": latency
        }))
        
        return response
    except Exception as e:
        print(f"Error scoring session: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/v1/health")
async def health():
    return {
        "status": "healthy",
        "models_loaded": detector is not None,
        "timestamp": time.time()
    }

@app.get("/v1/stats")
async def stats():
    if decision_engine:
        return decision_engine.get_stats()
    return {}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
