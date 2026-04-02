from pydantic import BaseModel, Field
from typing import List, Dict, Optional

class MouseEvent(BaseModel):
    t: float
    ev: str
    x: float
    y: float
    b: int
    tgt: str
    dx: float = 0.0
    dy: float = 0.0

class Metadata(BaseModel):
    url: Optional[str] = None
    referrer: Optional[str] = None
    timestamp: int

class Fingerprint(BaseModel):
    screen_w: int
    screen_h: int
    ua: str
    tz: str
    lang: str
    cores: int
    mem: int
    touch: bool

class ScoreRequest(BaseModel):
    session_id: str
    events: List[MouseEvent]
    target_x: float
    target_y: float
    fingerprint: Optional[Fingerprint] = None
    metadata: Optional[Metadata] = None

class ScoreResponse(BaseModel):
    session_id: str
    score: float
    action: str
    challenge_type: Optional[str] = None
    rationale: str
    agent_type: str
    risk_level: str
    confidence: float
    triggered_rules: List[str]
    latency_ms: float
    fingerprint_hash: str
    usage_stats: Optional[dict] = None
