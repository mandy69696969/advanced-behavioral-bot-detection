from fastapi import FastAPI, HTTPException, Header, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import time
import json
import os
import sys
from typing import Optional

# Ensure root is in path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

# Import schemas
from bot_detector.api.schemas import ScoreRequest, ScoreResponse

# Import new modules
from bot_detector.models.ensemble import BotDetector
from bot_detector.decision.engine import DecisionEngine
from bot_detector.privacy.anonymizer import Anonymizer
from bot_detector.privacy.dp_noise import DifferentialPrivacy
from bot_detector.intelligence.agent_classifier import AgentClassifier
from bot_detector.intelligence.signature_engine import SignatureEngine
from bot_detector.fingerprint.device_fingerprint import DeviceFingerprint
from bot_detector.analytics.rate_monitor import RateMonitor
from bot_detector.security.endpoint_analyzer import EndpointAnalyzer
from bot_detector.service.api_keys import SaaSManager
from bot_detector.analytics.analytics_engine import AnalyticsEngine
from bot_detector.service.config_manager import ConfigManager

# Instances
detector = None
decision_engine = None
anonymizer = Anonymizer()
config = ConfigManager()
dp = DifferentialPrivacy(epsilon=config.get('dp_epsilon', 0.1))
classifier = AgentClassifier()
signature_engine = SignatureEngine()
fp_engine = DeviceFingerprint()
rate_monitor = RateMonitor()
security_analyzer = EndpointAnalyzer()
saas_manager = SaaSManager()
analytics = AnalyticsEngine()

@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector, decision_engine
    detector = BotDetector()
    decision_engine = DecisionEngine()
    yield

app = FastAPI(title="Bot Detector SaaS API", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

async def verify_api_key(x_api_key: str = Header(...)):
    if not saas_manager.validate_key(x_api_key):
        raise HTTPException(status_code=401, detail="Invalid API Key")
    return x_api_key

@app.post("/v1/score", response_model=ScoreResponse)
async def score_session(request_data: ScoreRequest, req: Request, api_key: str = Depends(verify_api_key)):
    print(f"[API] Received request for session: {request_data.session_id}")
    start_time = time.perf_counter()
    client_ip = req.client.host
    
    try:
        # 1. Rate Monitoring
        if rate_monitor.log_request(client_ip):
            # High frequency - force block logic
            score_override = 1.0
        else:
            score_override = None

        # 2. Fingerprinting
        fp_hash = "none"
        fp_risk = 0.0
        if request_data.fingerprint:
            fp_dict = request_data.fingerprint.model_dump()
            fp_hash = fp_engine.generate(fp_dict)
            fp_risk = fp_engine.analyze_risk(fp_dict)

        # 3. Privacy Layer (Anonymization)
        anon_session = anonymizer.hash_session(request_data.session_id)
        
        # 4. Behavioral Detection
        raw_events = [e.model_dump() for e in request_data.events]
        # DP Noise (minimal perturbation for privacy)
        perturbed_events = dp.perturb_coords(raw_events)
        
        result = detector.predict(perturbed_events, request_data.target_x, request_data.target_y)
        
        # Merge risks
        final_score = max(result['score'], fp_risk)
        if score_override:
            final_score = score_override
            
        # 5. Agent Classification
        agent_type = classifier.classify(result.get('features', {}), final_score)
        risk_level = classifier.get_risk_level(agent_type)
        
        # 6. Decision Engine (Adaptive Auth)
        decision = decision_engine.decide(final_score, anon_session)
        
        # 7. Security Analysis
        security_report = security_analyzer.analyze("/v1/score", decision)
        
        # 8. SaaS Usage & Logging
        saas_manager.track_usage(api_key)
        
        latency = (time.perf_counter() - start_time) * 1000
        
        # Log to analytics
        log_entry = {
            "score": final_score,
            "decision": decision['action'],
            "agent_type": agent_type,
            "confidence": result['confidence'],
            "latency_ms": latency
        }
        analytics.log_session(api_key, log_entry)
        
        return ScoreResponse(
            session_id=anon_session,
            score=final_score,
            action=decision['action'],
            challenge_type=decision['challenge_type'],
            rationale=decision['rationale'],
            agent_type=agent_type,
            risk_level=risk_level,
            confidence=result['confidence'],
            triggered_rules=result['triggered_rules'],
            latency_ms=latency,
            fingerprint_hash=fp_hash,
            usage_stats=saas_manager.get_stats(api_key)
        )
        
    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/v1/stats")
async def get_stats(api_key: str = Depends(verify_api_key)):
    return analytics.get_stats(api_key)

@app.get("/v1/settings")
async def get_settings(api_key: str = Depends(verify_api_key)):
    return config.settings

@app.get("/v1/health")
async def health():
    return {"status": "active", "version": "2.0.0", "uptime": time.time()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
